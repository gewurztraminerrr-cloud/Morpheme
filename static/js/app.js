// Disable browser's automatic scroll restoration on navigation/reload
if ('scrollRestoration' in history) {
    history.scrollRestoration = 'manual';
}

// Client Auto-Sync Version Check
const CURRENT_APP_BUILD = '33215';
(function() {
    try {
        localStorage.setItem('morpheme_build_version', CURRENT_APP_BUILD);
        sessionStorage.removeItem('morpheme_reload_done');
        sessionStorage.removeItem('morpheme_gateway_passed');
    } catch(e) {}
})();

// Fetch with a hard timeout so slow/stalled API calls never hang the gateway screen
function fetchWithTimeout(url, options, timeoutMs) {
    timeoutMs = timeoutMs || 6000;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const opts = Object.assign({}, options || {}, { signal: controller.signal });
    return fetch(url, opts).finally(() => clearTimeout(timer));
}

// Top Menu Bar Height Measurement & Synchronization
function updateTopMenuHeight() {
    const bar = document.getElementById('top-menu-bar') || document.querySelector('.header');
    if (bar) {
        const h = bar.offsetHeight;
        if (h > 0) {
            document.documentElement.style.setProperty('--top-menu-height', h + 'px');
            const spacer = document.getElementById('top-menu-spacer');
            if (spacer) {
                spacer.style.height = h + 'px';
            }
        }
    }
}
window.updateTopMenuHeight = updateTopMenuHeight;
window.addEventListener('resize', updateTopMenuHeight);
window.addEventListener('DOMContentLoaded', updateTopMenuHeight);

// Navigation system
const pages = {
    'nav-login-btn': 'page-login',
    'btn-how-to-play': 'page-how-to-play',
    'btn-lobby': 'page-lobby',
    'btn-play': 'page-play',
    'btn-leaderboards': 'page-leaderboards',
    'nav-tournaments-btn': 'page-tournaments',
    'nav-profile-btn': 'page-profile',
    'btn-forums': 'page-forums',
    'btn-tools': 'page-tools',
    'btn-settings': 'page-settings',
    'nav-donate-btn': 'page-donate'
};

const _storedUserOnLoad = ((localStorage.getItem('morpheme_logged_out') !== 'true' && sessionStorage.getItem('morpheme_logged_out') !== 'true') ? localStorage.getItem('morpheme_username') : null);
let currentUser = window.currentUser || _storedUserOnLoad || null;
if (currentUser) {
    window.currentUser = currentUser;
}
let currentUserEmail = window.currentUserEmail || null;
let selectedRoom = null;
let sessionStartTime = Date.now();
window.sessionStartTime = sessionStartTime;
window.currentUserIsMod = (localStorage.getItem('morpheme_is_mod') === 'true');
window.currentUserIsRootMod = false;

window.currentUserConfigRatings = {};
window.currentUserTimezone = window.currentUserTimezone || (function() {
    try {
        const stored = localStorage.getItem('morpheme_timezone');
        if (stored) return stored;
    } catch (_) {}
    return 'auto';
})();
window.currentUserFlag = localStorage.getItem('morpheme_country_flag') || '';

function setCurrentUser(username, email = null, isGuest = false, isMod = null, rating = null) {
    if (!username) {
        currentUser = null;
        window.currentUser = null;
        window.currentUserEmail = null;
        window.currentUserIsGuest = false;
        window.currentUserIsMod = false;
        window.currentUserIsRootMod = false;
        try { localStorage.removeItem('morpheme_is_mod'); } catch (e) {}
        if (typeof updateAuthUI === 'function') {
            updateAuthUI();
        }
        return;
    }
    const isLoggedOut = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
    if (isLoggedOut) {
        console.warn('[Auth] Attempted setCurrentUser while logged out explicitly; ignoring:', username);
        return;
    }
    currentUser = username;
    window.currentUser = username;
    if (email !== null) {
        currentUserEmail = email;
        window.currentUserEmail = email;
    }
    if (isGuest !== null) {
        window.currentUserIsGuest = Boolean(isGuest);
    }
    if (isMod !== null) {
        window.currentUserIsMod = Boolean(isMod);
        try { localStorage.setItem('morpheme_is_mod', isMod ? 'true' : 'false'); } catch (e) {}
    } else if (localStorage.getItem('morpheme_is_mod') !== null) {
        window.currentUserIsMod = (localStorage.getItem('morpheme_is_mod') === 'true');
    }
    if (rating !== null) {
        window.currentUserRating = rating;
        window.lastPlayerRating = rating;
    }
    localStorage.setItem('morpheme_username', username);
    sessionStorage.removeItem('morpheme_logged_out');
    localStorage.removeItem('morpheme_logged_out');
    if (typeof window.applyAllSettingsImmediate === 'function') {
        window.applyAllSettingsImmediate();
    }
    if (typeof updateAuthUI === 'function') {
        updateAuthUI(rating || window.currentUserRating || window.lastPlayerRating);
    }
    if (typeof loadCurrentUserConfigRatings === 'function' && !window.currentUserIsGuest) {
        try { loadCurrentUserConfigRatings(); } catch (_) {}
    }
}
window.setCurrentUser = setCurrentUser;
window.getCurrentUser = () => currentUser || window.currentUser;
try {
    const _savedUid = localStorage.getItem('morpheme_user_id');
    if (_savedUid) window.currentUserId = parseInt(_savedUid) || _savedUid;
} catch (e) {}

window.TIMEZONE_LABELS = {
    'auto': 'Auto (Device Local)',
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

window.TIMEZONE_ABBR_MAP = {
    'America/New_York': 'ET',
    'America/Toronto': 'ET',
    'America/Montreal': 'ET',
    'America/Detroit': 'ET',
    'America/Kentucky/Louisville': 'ET',
    'America/Indiana/Indianapolis': 'ET',
    'America/Chicago': 'CT',
    'America/Winnipeg': 'CT',
    'America/Regina': 'CT',
    'America/Swift_Current': 'CT',
    'America/Rainy_River': 'CT',
    'America/Rankin_Inlet': 'CT',
    'America/Resolute': 'CT',
    'America/Coral_Harbour': 'CT',
    'America/Atikokan': 'CT',
    'America/Menominee': 'CT',
    'America/Matamoros': 'CT',
    'Canada/Central': 'CT',
    'Canada/Saskatchewan': 'CT',
    'Canada/East-Saskatchewan': 'CT',
    'CST6CDT': 'CT',
    'US/Central': 'CT',
    'America/Denver': 'MT',
    'America/Edmonton': 'MT',
    'America/Boise': 'MT',
    'America/Phoenix': 'MST',
    'America/Whitehorse': 'MST',
    'America/Dawson': 'MST',
    'America/Creston': 'MST',
    'America/Fort_Nelson': 'MST',
    'America/Yellowknife': 'MT',
    'America/Inuvik': 'MT',
    'America/Cambridge_Bay': 'MT',
    'Canada/Mountain': 'MT',
    'Canada/Yukon': 'MST',
    'MST7MDT': 'MT',
    'US/Mountain': 'MT',
    'US/Arizona': 'MST',
    'America/Los_Angeles': 'PT',
    'America/Vancouver': 'PT',
    'America/Tijuana': 'PT',
    'Canada/Pacific': 'PT',
    'PST8PDT': 'PT',
    'US/Pacific': 'PT',
    'America/Anchorage': 'AKT',
    'America/Juneau': 'AKT',
    'America/Sitka': 'AKT',
    'America/Yakutat': 'AKT',
    'America/Nome': 'AKT',
    'America/Metlakatla': 'AKT',
    'Pacific/Honolulu': 'HST',
    'America/Sao_Paulo': 'BRT',
    'Europe/London': 'GMT',
    'Europe/Dublin': 'GMT',
    'Europe/Paris': 'CET',
    'Europe/Berlin': 'CET',
    'Europe/Rome': 'CET',
    'Europe/Madrid': 'CET',
    'Europe/Athens': 'EET',
    'Europe/Helsinki': 'EET',
    'Europe/Moscow': 'MSK',
    'Asia/Dubai': 'GST',
    'Asia/Kolkata': 'IST',
    'Asia/Bangkok': 'ICT',
    'Asia/Singapore': 'SGT',
    'Asia/Hong_Kong': 'HKT',
    'Asia/Shanghai': 'CST',
    'Asia/Tokyo': 'JST',
    'Asia/Seoul': 'KST',
    'Australia/Perth': 'AWST',
    'Australia/Adelaide': 'ACST',
    'Australia/Darwin': 'ACST',
    'Australia/Sydney': 'AEST',
    'Australia/Melbourne': 'AEST',
    'Australia/Brisbane': 'AEST',
    'Pacific/Auckland': 'NZST',
    'UTC': 'UTC'
};

window.getEffectiveTimezone = function(customTz = null) {
    if (customTz) {
        return customTz === 'auto' ? null : customTz;
    }
    const current = window.currentUserTimezone;
    if (current === 'auto') {
        return null;
    }
    if (current && current !== 'auto') {
        return current;
    }
    try {
        const stored = typeof localStorage !== 'undefined' ? localStorage.getItem('morpheme_timezone') : null;
        if (stored) {
            return stored === 'auto' ? null : stored;
        }
    } catch (_) {}
    return null;
};

window.getAppTimezoneAbbr = function(tz, rawAbbr) {
    if (tz && tz !== 'auto' && window.TIMEZONE_ABBR_MAP && window.TIMEZONE_ABBR_MAP[tz]) {
        return window.TIMEZONE_ABBR_MAP[tz];
    }
    let devTz = null;
    try {
        if (typeof Intl !== 'undefined' && Intl.DateTimeFormat) {
            devTz = Intl.DateTimeFormat().resolvedOptions().timeZone;
        }
    } catch (_) {}

    if (devTz) {
        if (window.TIMEZONE_ABBR_MAP && window.TIMEZONE_ABBR_MAP[devTz]) {
            return window.TIMEZONE_ABBR_MAP[devTz];
        }
        const lowDev = devTz.toLowerCase();
        if (lowDev.includes('winnipeg') || lowDev.includes('regina') || lowDev.includes('saskatchewan') || lowDev.includes('central') || lowDev.includes('chicago') || lowDev.includes('manitoba') || lowDev.includes('swift_current') || lowDev.includes('rainy_river')) {
            return 'CT';
        }
        if (lowDev.includes('denver') || lowDev.includes('edmonton') || lowDev.includes('mountain') || lowDev.includes('phoenix') || lowDev.includes('whitehorse') || lowDev.includes('yukon') || lowDev.includes('boise')) {
            return 'MT';
        }
        if (lowDev.includes('los_angeles') || lowDev.includes('vancouver') || lowDev.includes('pacific') || lowDev.includes('tijuana')) {
            return 'PT';
        }
        if (lowDev.includes('new_york') || lowDev.includes('toronto') || lowDev.includes('montreal') || lowDev.includes('eastern') || lowDev.includes('detroit')) {
            return 'ET';
        }
    }

    const abbr = String(rawAbbr || '').trim().toUpperCase();
    if (abbr === 'CST' || abbr === 'CDT') return 'CT';
    if (abbr === 'EST' || abbr === 'EDT') return 'ET';
    if (abbr === 'PST' || abbr === 'PDT') return 'PT';
    if (abbr === 'MST' || abbr === 'MDT') return 'MT';
    if (abbr === 'AKST' || abbr === 'AKDT') return 'AKT';
    if (abbr === 'HST' || abbr === 'HDT') return 'HST';
    if (abbr === 'BST' || abbr === 'GMT') return 'GMT';
    if (abbr === 'CET' || abbr === 'CEST') return 'CET';
    if (abbr === 'EET' || abbr === 'EEST') return 'EET';
    if (abbr === 'AEST' || abbr === 'AEDT') return 'AEST';
    if (abbr === 'ACST' || abbr === 'ACDT') return 'ACST';
    if (abbr === 'AWST') return 'AWST';
    if (abbr === 'NZST' || abbr === 'NZDT') return 'NZST';
    return abbr;
};

function formatAppDate(val, includeTime = false, customTz = null) {
    if (!val && val !== 0) return '-';
    let d;
    if (typeof val === 'number') {
        d = new Date(val < 1e11 ? val * 1000 : val);
    } else if (typeof val === 'string') {
        const iso = (val.includes('Z') || val.includes('+')) ? val.replace(' ', 'T') : val.replace(' ', 'T') + 'Z';
        d = new Date(iso);
        if (isNaN(d.getTime())) {
            d = new Date(val);
        }
    } else if (val instanceof Date) {
        d = val;
    } else {
        return String(val);
    }
    if (isNaN(d.getTime())) return String(val);

    const tz = (typeof window.getEffectiveTimezone === 'function')
        ? window.getEffectiveTimezone(customTz)
        : (customTz && customTz !== 'auto' ? customTz : (window.currentUserTimezone && window.currentUserTimezone !== 'auto' ? window.currentUserTimezone : undefined));

    try {
        const dtf = new Intl.DateTimeFormat('en-US', {
            day: '2-digit',
            month: '2-digit',
            year: 'numeric',
            hour: includeTime ? 'numeric' : undefined,
            minute: includeTime ? '2-digit' : undefined,
            hour12: true,
            timeZoneName: includeTime ? 'short' : undefined,
            timeZone: tz || undefined
        });
        const parts = dtf.formatToParts(d);
        const p = {};
        for (const part of parts) {
            p[part.type] = part.value;
        }
        const dateStr = `${p.day}/${p.month}/${p.year}`;
        if (includeTime) {
            const h = p.hour;
            const m = p.minute;
            const ampm = (p.dayPeriod || '').toUpperCase();
            const rawTzAbbr = p.timeZoneName || '';
            const tzAbbr = (typeof window.getAppTimezoneAbbr === 'function')
                ? window.getAppTimezoneAbbr(tz, rawTzAbbr)
                : rawTzAbbr;
            return `${dateStr} ${h}:${m} ${ampm}${tzAbbr ? ' ' + tzAbbr : ''}`.trim();
        }
        return dateStr;
    } catch (e) {
        const day = String(d.getDate()).padStart(2, '0');
        const month = String(d.getMonth() + 1).padStart(2, '0');
        const year = d.getFullYear();
        const dateStr = `${day}/${month}/${year}`;
        if (includeTime) {
            let hours = d.getHours();
            const minutes = String(d.getMinutes()).padStart(2, '0');
            const ampm = hours >= 12 ? 'PM' : 'AM';
            hours = hours % 12 || 12;
            const fallbackAbbr = (typeof window.getAppTimezoneAbbr === 'function')
                ? ` ${window.getAppTimezoneAbbr(tz, '')}`
                : (tz && window.TIMEZONE_ABBR_MAP && window.TIMEZONE_ABBR_MAP[tz] ? ` ${window.TIMEZONE_ABBR_MAP[tz]}` : '');
            return `${dateStr} ${hours}:${minutes} ${ampm}${fallbackAbbr.trim() ? fallbackAbbr : ''}`;
        }
        return dateStr;
    }
}
window.formatAppDate = formatAppDate;

function formatTimeoutTimestamp(val) {
    if (!val) return '';
    let iso = String(val).trim();
    if (iso.endsWith(' UTC')) {
        iso = iso.replace(/ UTC$/, 'Z').replace(' ', 'T');
    } else if (!iso.includes('Z') && !iso.includes('+')) {
        iso = iso.replace(' ', 'T') + 'Z';
    }
    const d = new Date(iso);
    if (isNaN(d.getTime())) return String(val);

    if (typeof window.formatTournamentStartDate === 'function') {
        return window.formatTournamentStartDate(d.getTime());
    }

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
window.formatTimeoutTimestamp = formatTimeoutTimestamp;

async function loadCurrentUserConfigRatings() {
    if (!window.currentUser || window.currentUserIsGuest) {
        window.currentUserConfigRatings = {};
        return;
    }
    try {
        const resp = await fetch(`/api/profile/${encodeURIComponent(window.currentUser)}?t=${Date.now()}`);
        const data = await resp.json();
        if (data) {
            if (data.timezone) {
                window.currentUserTimezone = data.timezone;
                try { localStorage.setItem('morpheme_timezone', data.timezone); } catch (e) {}
                if (typeof window.refreshLobbyChatDates === 'function') {
                    window.refreshLobbyChatDates();
                }
                if (typeof window.refreshCurrentToolDates === 'function') {
                    window.refreshCurrentToolDates();
                }
            }
            if (data.country_flag) {
                window.currentUserFlag = data.country_flag;
                try { localStorage.setItem('morpheme_country_flag', data.country_flag); } catch (e) {}
                if (window.renderMorphemeStore) window.renderMorphemeStore();
            }
            if (data.config_ratings) {
                window.currentUserConfigRatings = data.config_ratings;
                console.log('Loaded config ratings for current user:', window.currentUserConfigRatings);
            }
            if (window.currentLobbyConfig) {
                const activeCfg = window.currentLobbyConfig;
                if (window.updateMyRatingButton) {
                    window.updateMyRatingButton(
                        activeCfg.gameType,
                        activeCfg.boardDimensions,
                        activeCfg.timeLimit
                    );
                } else {
                    const ratingBtn = document.getElementById('my-rating-btn');
                    if (ratingBtn && typeof window.getUserConfigRating === 'function') {
                        const exact = window.getUserConfigRating(activeCfg.gameType, activeCfg.boardDimensions, activeCfg.timeLimit);
                        ratingBtn.innerHTML = `<span class="my-rating-label">My Rating</span> <span class="my-rating-val">(${exact})</span>`;
                        ratingBtn.dataset.rating = exact;
                        ratingBtn.style.display = 'flex';
                    }
                }
            } else {
                const ratingBtn = document.getElementById('my-rating-btn');
                if (ratingBtn) {
                    ratingBtn.innerHTML = '<span class="my-rating-label">My Rating</span>';
                    ratingBtn.removeAttribute('data-rating');
                }
            }
        } else {
            window.currentUserConfigRatings = {};
        }
    } catch (e) {
        console.error('Failed to load user config ratings:', e);
        window.currentUserConfigRatings = {};
    }
}
window.loadCurrentUserConfigRatings = loadCurrentUserConfigRatings;

// Define standardized rating ranges globaly for reuse
const RATING_RANGES = [
    // --- THE CLIMB (1 - 1399) ---
    // Greens (1 - 699): The Foundation
    { min: 1, max: 99, color: '#e6ffe6', label: '1 - 99', name: 'Initiate', desc: "You've taken your first step into Morpheme! Every expert started right here. Focus on learning the grid layouts, and watch your score climb!" },
    { min: 100, max: 199, color: '#ccffcc', label: '100 - 199', name: 'Apprentice', desc: "You're building a solid foundation. You've learned the basics and are beginning to spot longer words. Keep practicing to sharpen your vocabulary!" },
    { min: 200, max: 299, color: '#99ff99', label: '200 - 299', name: 'Practitioner', desc: "Your skills are growing! You're consistently finding good words and adjusting to different board parameters. Keep pushing your limits!" },
    { min: 300, max: 399, color: '#66ff66', label: '300 - 399', name: 'Scholar', desc: "A dedicated student of the game! Your knowledge of prefixes, suffixes, and word structures is starting to show. You're well on your way to mastery." },
    { min: 400, max: 499, color: '#33ff33', label: '400 - 499', name: 'Adept', desc: "You've achieved impressive proficiency! You spot high-value words quickly and navigate complex grid patterns with ease. Excellent progress!" },
    { min: 500, max: 599, color: '#00ff00', label: '500 - 599', name: 'Specialist', desc: "Your gameplay is highly focused and efficient. You excel under pressure and can turn any difficult board into a high-scoring round. Keep it up!" },
    { min: 600, max: 699, color: '#00cc00', label: '600 - 699', name: 'Expert', desc: "An expert word finder! Your vocabulary is extensive, and you consistently dominate standard rooms. You have a deep understanding of board dynamics." },

    // Blues (700 - 1399): The Sky & Ocean
    { min: 700, max: 799, color: '#66ccff', label: '700 - 799', name: 'Vanguard', desc: "You're at the forefront of the competition! You lead the pack with quick reflexes and strategic word selections. You're ready for the highest tiers." },
    { min: 800, max: 899, color: '#33bbff', label: '800 - 899', name: 'Sentinel', desc: "A watchful guardian of the leaderboard! Your defensive and offensive strategies are perfectly balanced. You rarely miss a high-value bonus word." },
    { min: 900, max: 999, color: '#00aaff', label: '900 - 999', name: 'Strategist', desc: "A master of tactics! You plan your moves ahead, using Either/Or and Valued Letters formats to maximize every single point. Brilliant mind!" },
    { min: 1000, max: 1099, color: '#0088ff', label: '1000 - 1099', name: 'Tactician', desc: "Precision is your weapon! You execute perfect paths and find obscure combinations that others overlook. A truly formidable competitor." },
    { min: 1100, max: 1199, color: '#0066ff', label: '1100 - 1199', name: 'Virtuoso', desc: "Your play style is an art form! You glide through the grid with incredible speed and fluidity, putting on a clinic in every round." },
    { min: 1200, max: 1299, color: '#0044ff', label: '1200 - 1299', name: 'Master', desc: "You have achieved true mastery! Your name commands respect on the server. You play with absolute confidence and standard-setting execution." },
    { min: 1300, max: 1399, color: '#0000ff', label: '1300 - 1399', name: 'Grandmaster', desc: "One of the absolute elite! Your deep understanding of the game's mechanics is matched only by your vast vocabulary. A legendary competitor." },

    // --- THE HEAT (1400 - 2499) ---
    // Yellows → light-to-dark progression into oranges
    { min: 1400, max: 1499, color: '#ffff99', label: '1400 - 1499', name: 'Elite', desc: "A rare tier of excellence! You've broken into the highest brackets through sheer dedication and skill. You are an inspiration to other players." },      // Pale lemon yellow
    { min: 1500, max: 1599, color: '#ffff00', label: '1500 - 1599', name: 'Champion', desc: "A true champion of Morpheme! You thrive in the most intense rooms and tournaments, consistently rising to meet every challenge." },   // True pure yellow
    { min: 1600, max: 1699, color: '#ffd700', label: '1600 - 1699', name: 'Titan', desc: "A colossal force on the board! Your presence dominates any room you enter, and your high scores are a testament to your outstanding ability." },      // Rich golden yellow
    { min: 1700, max: 1799, color: '#ffaa00', label: '1700 - 1799', name: 'Paragon', desc: "The model of perfect play! You demonstrate flawless word-finding ability and strategic positioning in every single round." },    // Deep amber

    // Oranges
    { min: 1800, max: 1899, color: '#ff8800', label: '1800 - 1899', name: 'Sovereign', desc: "You rule the grids! Your deep vocabulary and tactical dominance make you almost unbeatable. You set the standard for high-level play." },
    { min: 1900, max: 1999, color: '#ff6600', label: '1900 - 1999', name: 'Exalted', desc: "Held in the highest regard by the community! Your play is exceptionally creative, finding words in positions that seem impossible to others." },
    { min: 2000, max: 2099, color: '#ff4400', label: '2000 - 2099', name: 'Overlord', desc: "Unrivaled control and dominance! You dictate the pace of the game, leaving opponents in awe of your rapid word discovery and execution." },
    { min: 2100, max: 2199, color: '#ff2200', label: '2100 - 2199', name: 'Conqueror', desc: "You have conquered all standard challenges! Your strategic mastery is absolute, and you represent the pinnacle of mortal word-finding ability." },

    // Reds
    { min: 2200, max: 2299, color: '#ff0000', label: '2200 - 2299', name: 'Warlord', desc: "A fierce and relentless competitor! You battle through the toughest boards with unmatched intensity and drive, claiming victory after victory." },
    { min: 2300, max: 2399, color: '#e60000', label: '2300 - 2399', name: 'Juggernaut', desc: "An unstoppable force! No board layout or complex format can slow you down. You crush high-score records with ease." },
    { min: 2400, max: 2499, color: '#cc0000', label: '2400 - 2499', name: 'Apex', desc: "At the very top of the food chain! Your play is exceptionally sharp and deadly accurate. You stand as one of the ultimate players." },

    // --- THE VOID (2500 - 6000+) ---
    { min: 2500, max: 2599, color: '#b30000', label: '2500 - 2599', name: 'Harbinger', desc: "A sign of what's to come! Your play style is futuristic and incredibly advanced, hinting at a level of skill that transcends normal limits." },
    { min: 2600, max: 2699, color: '#990000', label: '2600 - 2699', name: 'Oracle', desc: "You see paths before they even register to others! Your foresight and pattern recognition are supernatural. A true visionary of the grid." },
    { min: 2700, max: 2799, color: '#800000', label: '2700 - 2799', name: 'Revenant', desc: "A relentless spirit that never yields! You make legendary comebacks and find spectacular high-value words under absolute pressure." },
    { min: 2800, max: 2899, color: '#660000', label: '2800 - 2899', name: 'Specter', desc: "A hauntingly fast presence! You sweep through the board invisibly and discover complex sequences before anyone else can react." },
    { min: 2900, max: 2999, color: '#4d0000', label: '2900 - 2999', name: 'Phantom', desc: "Elusive, fast, and incredibly precise! You maneuver through the grid like a shadow, leaving opponents wondering how you found those words." },

    { min: 3000, max: 3999, color: '#330000', label: '3000 - 3999', name: 'Ascendant', desc: "You have ascended past human limitations! Your play is transcendent, demonstrating a level of speed and vocabulary that is truly awe-inspiring." },
    { min: 4000, max: 4999, color: '#220000', label: '4000 - 4999', name: 'Transcendent', desc: "You exist in a state of pure grid enlightenment! Every move is optimal, and your high scores are legendary achievements in Morpheme history." },
    { min: 5000, max: 5999, color: '#110000', label: '5000 - 5999', name: 'Ethereal', desc: "A legend whispered in the lobby! Your skill is so rarefied and perfect that it seems almost mythical. You represent the peak of absolute dedication." },
    { min: 6000, max: 6999, color: '#000000', label: '6000 - 6999', name: 'ALIEN BEING', desc: "An otherworldly intelligence! Your word-finding speed and pattern execution defy all logic and human capability. Absolute perfection." },
    { min: 7000, max: 99999, color: '#a020f0', label: '7000+', name: 'SINGULARITY', desc: "You are the board, and the board is you! You have achieved infinite complexity, collapsing all word-finding possibilities into instantaneous mastery." }
];

// Single Instance Logic (Harden to prevent self-collision)
async function validateSingleInstance() {
    if (window.location.search.includes('force=true')) return true;
    
    return new Promise((resolve) => {
        const instanceId = Math.random().toString(36).substring(7);
        const channel = new BroadcastChannel('morpheme_instance');
        let duplicateFound = false;

        channel.onmessage = (event) => {
            if (event.data.type === 'PING' && event.data.senderId !== instanceId) {
                channel.postMessage({ type: 'PONG', senderId: instanceId });
            } else if (event.data.type === 'PONG' && event.data.senderId !== instanceId) {
                console.warn('[app.js] Duplicate Morpheme instance detected via BroadcastChannel.');
                duplicateFound = true;
                showAlreadyOpenScreen();
                resolve(false);
            }
        };

        // Ping and wait a short moment for a response
        channel.postMessage({ type: 'PING', senderId: instanceId });
        
        // Ensure we always resolve even if BroadcastChannel is blocked or fails
        setTimeout(() => {
            if (!duplicateFound) {
                console.info('[app.js] Instance validation passed (no duplicate found).');
                resolve(true); 
            }
        }, 150); 
    });
}

function showAlreadyOpenScreen() {
    document.body.innerHTML = `
        <div id="already-open-blocker" style="
            display: flex; 
            justify-content: center; 
            align-items: center; 
            height: 100vh; 
            background: #0d1117; 
            color: #fff; 
            font-family: 'Inter', sans-serif; 
            text-align: center;
            padding: 20px;
            position: fixed;
            top: 0; left: 0; width: 100%;
            z-index: 999999;
        ">
            <div style="background: rgba(255,255,255,0.05); padding: 40px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.1); max-width: 500px;">
                <img src="/static/images/morpheme.png" style="width: 80px; margin-bottom: 20px;">
                <h1 style="color: var(--accent-color, #e74c3c); margin-bottom: 10px;">Morpheme is already open</h1>
                <p style="color: #8b949e; line-height: 1.6; margin-bottom: 25px;">
                    To prevent rating desync and session issues, Morpheme's restricted to one tab at a time.
                </p>
                <div style="display: flex; gap: 10px; justify-content: center;">
                    <button onclick="window.close()" style="padding: 10px 20px; background: #21262d; border: 1px solid #30363d; color: #c9d1d9; border-radius: 6px; cursor: pointer; font-weight: 600;">Close Tab</button>
                    <button onclick="window.location.href = window.location.pathname + '?force=true'" style="padding: 10px 20px; background: var(--accent-color, #e74c3c); border: none; color: #fff; border-radius: 6px; cursor: pointer; font-weight: 600;">Open Anyway</button>
                </div>
            </div>
        </div>
    `;
}

// Initialize app
document.addEventListener('DOMContentLoaded', async () => {
    // Check if the user's last visit was more than 10 minutes ago (server room expiration)
    try {
        const lastRoom = String(localStorage.getItem('last_joined_room') || (window.lastGameState && window.lastGameState.room_id) || '');
        const is24h = lastRoom.includes('24h') || lastRoom.includes('86400') || (window.lastGameState && (window.lastGameState.time_limit >= 7200 || window.lastGameState.game_type === '24h'));
        const lastActiveTime = parseInt(localStorage.getItem('morpheme_last_active_time') || localStorage.getItem('morpheme_last_active_timestamp') || '0', 10);
        const nowTime = Date.now();
        const exceededTimeout = (lastActiveTime > 0) && ((nowTime - lastActiveTime) >= 10 * 60 * 1000);
        if (exceededTimeout && !is24h) {
            console.log(`[app.js] Last visit was ${Math.round((nowTime - lastActiveTime) / 60000)} minutes ago (>= 10 minutes). Silently clearing room session without Session Expired notice.`);
            window._suppressInactivityNotice = true;
            sessionStorage.setItem('morpheme_suppress_inactivity_notice', 'true');
            localStorage.removeItem('last_joined_room');
            if (window.currentRoomId) window.currentRoomId = null;
            if (window.lastGameState) window.lastGameState = null;
        }
    } catch(e) {}

    // 1. Core UI Setup (Always Run First for Responsiveness)
    setupNavigation();
    setupModalListeners();
    setupAuth(); // Initialize auth listeners
    setupContactForm(); // Initialize contact form listeners
    setupFirstInteractionMusic(); // Ensure immediate audio unlock on first user gesture
    if (typeof handleLobbyMusicState === 'function') handleLobbyMusicState();
    setTimeout(() => {
        if (window.loadFAQUserCounts) window.loadFAQUserCounts();
        if (window.loadFAQDictionaryStats) window.loadFAQDictionaryStats();
    }, 2500);
    if (typeof loadCurrentUserConfigRatings === 'function') {
        try { loadCurrentUserConfigRatings(); } catch (_) {}
    }
    
    // Mobile restriction: Hide/filter out Cube/3D options
    if (typeof filterCubeOnMobile === 'function') {
        filterCubeOnMobile();
    }

    // Dynamic layout panel restructuring for mobile devices
    if (typeof adjustLobbyLayoutForDevice === 'function') {
        adjustLobbyLayoutForDevice();
    }

    // Mobile swipe listener for the top header navigation
    if (typeof setupMobileHeaderSwipe === 'function') {
        setupMobileHeaderSwipe();
    }

    // 2. Parallel Session & Single-Instance Validation (Non-blocking for instant Gateway render)
    window._sessionCheckPromise = checkSession();
    const [isSingle] = await Promise.all([
        validateSingleInstance(),
        window._sessionCheckPromise
    ]);
    if (!isSingle) return;

    // 3. Application Domain Logic
    if (typeof handleLobbyMusicState === 'function') handleLobbyMusicState();
    if (typeof checkLobbyNotice === 'function') checkLobbyNotice();
    
    // Setup Global Profile listeners
    setupGlobalProfileLogic();
    
    // Initial State Check
    requestAnimationFrame(() => {
        if (typeof checkNavVisibility === 'function') checkNavVisibility();
        if (typeof checkForumActivity === 'function') checkForumActivity();
    });

    // Handle initial navigation based on hash OR landing page
    const hash = window.location.hash || '';
    const privateActive = localStorage.getItem('private_match_active');

    // Clean up any stale tournament_play_active left from a previous session
    const tournamentActive = localStorage.getItem('tournament_play_active');
    if (tournamentActive) {
        try {
            const tCheck = await fetchWithTimeout('/api/tournament/game-state', { cache: 'no-store' }, 4000);
            const tData = await tCheck.json();
            if (tData.error) {
                console.log('[app.js] Clearing stale tournament_play_active:', tData.error);
                localStorage.removeItem('tournament_play_active');
            }
        } catch (e) {
            console.warn('[app.js] Could not verify tournament turn on startup:', e);
        }
    }

    // Gateway Button Handling & 3D Interactions (Available to authenticated and unauthenticated paths)
    let gatewayTransitioning = false;
    const executeGatewayTransition = async (e) => {
        if (gatewayTransitioning || window._gatewayTransitioning) return;
        gatewayTransitioning = true;
        window._gatewayTransitioning = true;
        window._gatewayPassed = true;
        try { sessionStorage.removeItem('morpheme_gateway_passed'); } catch (err) {}

        // Immediately put into effect all settings and the correct layout color the moment ENTER LOBBY is pressed
        try {
            let t = localStorage.getItem('morpheme_app_theme');
            if (!t || t === 'default') {
                const u = (localStorage.getItem('morpheme_username') || '').trim();
                const sKey = u ? ('morpheme_settings_' + u.toLowerCase()) : 'morpheme_settings_guest';
                const sData = localStorage.getItem(sKey);
                if (sData) {
                    const p = JSON.parse(sData);
                    if (p && p.app_theme && p.app_theme !== 'default') t = p.app_theme;
                }
            }
            if (t && t !== 'default') {
                document.body.className = document.body.className.replace(/\btheme-\S+/g, '').trim() + ' theme-' + t;
                if (document.documentElement) {
                    document.documentElement.className = document.documentElement.className.replace(/\btheme-\S+/g, '').trim() + ' theme-' + t;
                }
            }
        } catch (_) {}

        if (typeof window.applyAllSettingsImmediate === 'function') {
            window.applyAllSettingsImmediate();
        }

        // Immediately trigger mobile fullscreen synchronously on user gesture so notice appears on ENTER LOBBY
        if (typeof window.triggerMobileFullscreen === 'function') {
            window.triggerMobileFullscreen();
        }

        // Check if session check completed, only await if user not yet resolved
        let activeUser = currentUser || window.currentUser;
        if (!activeUser && window._sessionCheckPromise) {
            try { await window._sessionCheckPromise; } catch (err) {}
            activeUser = currentUser || window.currentUser;
        }
        if (!activeUser) {
            gatewayTransitioning = false;
            window._gatewayTransitioning = false;
            window._gatewayPassed = false;
            try { sessionStorage.removeItem('morpheme_gateway_passed'); } catch (err) {}
            window.currentPageId = 'page-login';
            showPage('page-login');
            if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
            return;
        }

        currentUser = activeUser;
        window.currentUser = activeUser;
        try {
            if (typeof updateAuthUI === 'function') {
                updateAuthUI();
            }
        } catch (uiErr) {
            console.error('[Gateway] updateAuthUI error:', uiErr);
        }

        window.currentPageId = 'page-lobby';
        window._lobbyEnterCooldown = true;

        const gatewayBtn = document.getElementById('btn-enter-lobby-gateway');
        if (gatewayBtn) {
            gatewayBtn.classList.remove('dragged-out');
            gatewayBtn.classList.add('pressed', 'flattened');
        }

        console.log(`[Gateway] Executing transition via event: ${e ? e.type : 'manual'}`);

        // 1. Trigger audio playback synchronously on direct user gesture so Chrome, Safari & Firefox start music instantly
        try {
            if (window.lobbyMusicEngine) {
                window.lobbyMusicEngine.play();
                if (typeof removeInteractionListeners === 'function') removeInteractionListeners();
            } else if (typeof window.triggerGatewayAudioImmediate === 'function') {
                window.triggerGatewayAudioImmediate();
                if (typeof removeInteractionListeners === 'function') removeInteractionListeners();
            }
        } catch (audioErr) {
            console.error('[LobbyMusic] Exception during synchronous gateway play initialization:', audioErr);
        }

        // 2. Synchronous room state reset for clean lobby entry
        try {
            localStorage.removeItem('private_match_active');
            localStorage.removeItem('tournament_play_active');
            localStorage.removeItem('last_joined_room');
            window.currentRoomId = null;
            window._userLeftRoom = false;
        } catch (_) {}

        // 3. Immediately fetch lobby stats in background
        try {
            fetch('/api/lobby-stats?_t=' + Date.now(), { cache: 'no-store' })
                .then(r => r.json())
                .then(data => {
                    if (data && data.stats && typeof window.applyLobbyStatsToButtons === 'function') {
                        window.applyLobbyStatsToButtons(data.stats);
                    }
                }).catch(() => {});
        } catch (e) {}

        // 4. Allow 120ms for the physical 3D flattening animation to complete visually before switching views
        setTimeout(() => {
            window._lobbySnapCancelled = false;
            window._lobbySnapToMainDone = false;
            if (typeof adjustLobbyLayoutForDevice === 'function') {
                adjustLobbyLayoutForDevice();
            }
            document.body.classList.remove('loading-active');
            document.body.classList.add('lobby-active');
            if (typeof window.applyAllSettingsImmediate === 'function') {
                window.applyAllSettingsImmediate();
            }

            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (isMobile) {
                const lobbyGrid = document.querySelector('.lobby-grid');
                const mainPanel = document.getElementById('mobile-panel-main');
                if (lobbyGrid && mainPanel) {
                    const soloPanel = document.getElementById('mobile-panel-solo') || lobbyGrid.firstElementChild;
                    const targetLeft = (mainPanel.offsetLeft > 0) ? mainPanel.offsetLeft : (soloPanel ? (soloPanel.offsetWidth || lobbyGrid.clientWidth) : lobbyGrid.clientWidth);
                    if (targetLeft > 0) lobbyGrid.scrollLeft = targetLeft;
                }
            }

            try {
                window._currentLobbyPanel = 'main';
                showPage('page-lobby');
                const navBtn = document.querySelector('.nav-btn[data-page="lobby"]');
                if (navBtn) updateActiveNav(navBtn);
                handleLobbyMusicState();
                try {
                    history.replaceState(null, null, '#page-lobby');
                } catch (e) {}
                if (typeof window.fetchLobbyStats === 'function') {
                    window.fetchLobbyStats('all');
                }
                if (typeof window.startStatsPolling === 'function') {
                    window.startStatsPolling();
                }
            } catch (transitionErr) {
                console.error('[Gateway] Exception performing page transition:', transitionErr);
            }
        }, 120);

        // Clear room-entry cooldown after 350ms so intentional clicks on lobby buttons are enabled
        // (prevents double clicks on ENTER LOBBY from mistakenly entering game rooms)
        setTimeout(() => {
            gatewayTransitioning = false;
            window._gatewayTransitioning = false;
            window._lobbyEnterCooldown = false;
        }, 350);
    };

    window.handleEnterLobbyClick = (btn, evt) => {
        if (window._preventGatewayClick || window._gatewayTransitioning) return;
        const gatewayBtn = document.getElementById('btn-enter-lobby-gateway');
        const housing = document.getElementById('gateway-housing');
        if (evt && evt.target && evt.target !== gatewayBtn && (!gatewayBtn || !gatewayBtn.contains(evt.target)) && evt.target !== housing && (!housing || !housing.contains(evt.target))) return;
        executeGatewayTransition(evt);
    };

    const executeLoginGatewayTransition = (e) => {
        if (gatewayTransitioning || window._gatewayTransitioning) return;
        window._gatewayTransitioning = true;
        window.currentPageId = 'page-login';
        const loginGwBtn = document.getElementById('btn-login-gateway');
        if (loginGwBtn) {
            loginGwBtn.classList.remove('dragged-out');
            loginGwBtn.classList.add('pressed', 'flattened');
        }

        setTimeout(() => {
            showPage('page-login');
            if (typeof window.refreshCaptchas === 'function') {
                window.refreshCaptchas();
            }
            window._gatewayTransitioning = false;
            if (loginGwBtn) {
                loginGwBtn.classList.remove('pressed', 'flattened', 'dragged-out');
            }
        }, 120);
    };

    window.handleLoginGatewayClick = (btn, evt) => {
        if (window._preventGatewayClick || window._gatewayTransitioning) return;
        const loginGwBtn = document.getElementById('btn-login-gateway');
        const housing = document.getElementById('gateway-housing');
        if (evt && evt.target && evt.target !== loginGwBtn && (!loginGwBtn || !loginGwBtn.contains(evt.target)) && evt.target !== housing && (!housing || !housing.contains(evt.target))) return;
        executeLoginGatewayTransition(evt);
    };

    function attach3DGatewayButtonInteractions(btn, onExecute) {
        if (!btn || btn._3dAttached) return;
        btn._3dAttached = true;
        let isPointerDown = false;
        let hasDraggedOut = false;
        let activePointerId = null;

        const housing = btn.closest ? (btn.closest('#gateway-housing') || btn.parentElement) : btn.parentElement;

        // Prevent native browser drag-and-drop or text selection on button
        btn.setAttribute('draggable', 'false');
        btn.addEventListener('dragstart', (e) => e.preventDefault());

        function getCoords(e) {
            if (!e) return null;
            if (e.touches && e.touches.length > 0) return { x: e.touches[0].clientX, y: e.touches[0].clientY };
            if (e.changedTouches && e.changedTouches.length > 0) return { x: e.changedTouches[0].clientX, y: e.changedTouches[0].clientY };
            if (typeof e.clientX === 'number' && !isNaN(e.clientX)) return { x: e.clientX, y: e.clientY };
            return null;
        }

        function isInsideButton(coords) {
            if (!coords) return false;
            const h = (housing && housing.getBoundingClientRect) ? housing : btn;
            const r = h.getBoundingClientRect();
            // The stationary housing socket defines the perimeter of the button
            return coords.x >= r.left &&
                   coords.x <= r.right &&
                   coords.y >= r.top &&
                   coords.y <= r.bottom;
        }

        const setStandingTall = () => {
            btn.classList.add('dragged-out');
            btn.classList.remove('pressed', 'flattened');
        };

        const setFlattened = () => {
            btn.classList.remove('dragged-out');
            btn.classList.add('pressed', 'flattened');
        };

        const handlePressMove = (e) => {
            if (!isPointerDown || gatewayTransitioning || window._gatewayTransitioning) return;
            const coords = getCoords(e);
            if (!coords) return;
            if (isInsideButton(coords)) {
                setFlattened();
            } else {
                hasDraggedOut = true;
                setStandingTall();
            }
        };

        const handlePressEnd = (e) => {
            if (!isPointerDown || gatewayTransitioning || window._gatewayTransitioning) {
                removeWindowTracking();
                return;
            }
            isPointerDown = false;
            removeWindowTracking();

            if (activePointerId !== null) {
                try {
                    if (btn.releasePointerCapture) btn.releasePointerCapture(activePointerId);
                    if (housing && housing.releasePointerCapture) housing.releasePointerCapture(activePointerId);
                } catch(_) {}
                activePointerId = null;
            }

            const coords = getCoords(e);
            const inside = coords ? isInsideButton(coords) : false;

            // Only cancel if user actively dragged out and released while outside
            if (hasDraggedOut && !inside) {
                setStandingTall();
                window._preventGatewayClick = true;
                setTimeout(() => {
                    window._preventGatewayClick = false;
                    btn.classList.remove('dragged-out');
                }, 250);
            } else {
                setFlattened();
                onExecute(e);
            }
        };

        const handlePressCancel = () => {
            if (!isPointerDown || gatewayTransitioning || window._gatewayTransitioning) {
                removeWindowTracking();
                return;
            }
            isPointerDown = false;
            removeWindowTracking();

            if (activePointerId !== null) {
                try {
                    if (btn.releasePointerCapture) btn.releasePointerCapture(activePointerId);
                    if (housing && housing.releasePointerCapture) housing.releasePointerCapture(activePointerId);
                } catch(_) {}
                activePointerId = null;
            }

            if (hasDraggedOut) {
                setStandingTall();
                window._preventGatewayClick = true;
                setTimeout(() => {
                    window._preventGatewayClick = false;
                    btn.classList.remove('dragged-out');
                }, 250);
            }
        };

        const addWindowTracking = () => {
            window.addEventListener('pointermove', handlePressMove, { passive: true });
            document.addEventListener('pointermove', handlePressMove, { passive: true });
            btn.addEventListener('pointermove', handlePressMove, { passive: true });

            window.addEventListener('mousemove', handlePressMove, { passive: true });
            document.addEventListener('mousemove', handlePressMove, { passive: true });
            btn.addEventListener('mousemove', handlePressMove, { passive: true });

            window.addEventListener('touchmove', handlePressMove, { passive: true });

            window.addEventListener('pointerup', handlePressEnd);
            document.addEventListener('pointerup', handlePressEnd);
            btn.addEventListener('pointerup', handlePressEnd);

            window.addEventListener('mouseup', handlePressEnd);
            document.addEventListener('mouseup', handlePressEnd);
            btn.addEventListener('mouseup', handlePressEnd);

            window.addEventListener('touchend', handlePressEnd);

            window.addEventListener('pointercancel', handlePressCancel);
            document.addEventListener('pointercancel', handlePressCancel);
            btn.addEventListener('pointercancel', handlePressCancel);

            window.addEventListener('touchcancel', handlePressCancel);
        };

        const removeWindowTracking = () => {
            window.removeEventListener('pointermove', handlePressMove);
            document.removeEventListener('pointermove', handlePressMove);
            btn.removeEventListener('pointermove', handlePressMove);

            window.removeEventListener('mousemove', handlePressMove);
            document.removeEventListener('mousemove', handlePressMove);
            btn.removeEventListener('mousemove', handlePressMove);

            window.removeEventListener('touchmove', handlePressMove);

            window.removeEventListener('pointerup', handlePressEnd);
            document.removeEventListener('pointerup', handlePressEnd);
            btn.removeEventListener('pointerup', handlePressEnd);

            window.removeEventListener('mouseup', handlePressEnd);
            document.removeEventListener('mouseup', handlePressEnd);
            btn.removeEventListener('mouseup', handlePressEnd);

            window.removeEventListener('touchend', handlePressEnd);

            window.removeEventListener('pointercancel', handlePressCancel);
            document.removeEventListener('pointercancel', handlePressCancel);
            btn.removeEventListener('pointercancel', handlePressCancel);

            window.removeEventListener('touchcancel', handlePressCancel);
        };

        const handlePressStart = (e) => {
            if (gatewayTransitioning || window._gatewayTransitioning) return;
            isPointerDown = true;
            hasDraggedOut = false;
            setFlattened();

            if (e && typeof e.pointerId === 'number') {
                const target = (e.target && e.target.setPointerCapture) ? e.target : btn;
                if (target && target.setPointerCapture) {
                    try {
                        target.setPointerCapture(e.pointerId);
                        activePointerId = e.pointerId;
                    } catch(_) {}
                }
            }

            addWindowTracking();

            if (btn.id === 'btn-enter-lobby-gateway') {
                if (typeof window.triggerMobileFullscreen === 'function') window.triggerMobileFullscreen();
                if (window.lobbyMusicEngine) window.lobbyMusicEngine.play();
                else if (typeof window.triggerGatewayAudioImmediate === 'function') window.triggerGatewayAudioImmediate();
            }
        };

        btn.addEventListener('pointerdown', handlePressStart);
        btn.addEventListener('touchstart', handlePressStart, { passive: true });
        btn.addEventListener('mousedown', (e) => {
            if (!isPointerDown) handlePressStart(e);
        });

        btn.addEventListener('click', (e) => {
            if (window._preventGatewayClick) {
                e.stopPropagation();
                e.preventDefault();
                return;
            }
            onExecute(e);
        });

        // Also allow the parent housing socket to trigger the button press if tapped around the edges
        if (housing && !housing._housingForwarderAttached) {
            housing._housingForwarderAttached = true;
            housing.setAttribute('draggable', 'false');
            housing.addEventListener('dragstart', (e) => e.preventDefault());
            housing.addEventListener('pointerdown', (e) => {
                if (e.target !== btn && !btn.contains(e.target)) {
                    handlePressStart(e);
                }
            });
            housing.addEventListener('touchstart', (e) => {
                if (e.target !== btn && !btn.contains(e.target)) {
                    handlePressStart(e);
                }
            }, { passive: true });
            housing.addEventListener('click', (e) => {
                if (window._preventGatewayClick) {
                    e.stopPropagation();
                    e.preventDefault();
                    return;
                }
                if (e.target !== btn && !btn.contains(e.target)) {
                    onExecute(e);
                }
            });
        }
    }

    const activePageEl = document.querySelector('.page.active');
    const activePageId = activePageEl ? activePageEl.id : '';

    // If user already clicked LOGIN or navigated to page-login, retain login view unconditionally
    if (window.currentPageId === 'page-login' || window.location.hash === '#page-login' || activePageId === 'page-login') {
        console.log('[app.js] User on or transitioning to page-login; retaining active login view.');
        showPage('page-login');
        const loginNavBtn = document.querySelector('.nav-btn[data-page="login"]');
        if (loginNavBtn) updateActiveNav(loginNavBtn);
        return;
    }

    const isLoggedOutExplicitly = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
    if (isLoggedOutExplicitly) {
        currentUser = null;
        window.currentUser = null;
    }

    const gatewayAlreadyPassed = (!isLoggedOutExplicitly) && (
        window._gatewayPassed ||
        window._gatewayTransitioning
    );

    if (gatewayAlreadyPassed) {
        console.log('[app.js] Gateway already passed by user; retaining active view.');
        window._gatewayPassed = true;
        if (window._isEnteringRoom || window._isCreatingRoom) {
            return;
        }
        const curPage = (window.currentPageId && window.currentPageId !== 'page-loading') ? window.currentPageId : 'page-lobby';
        showPage(curPage);
        const targetNav = curPage.replace('page-', '');
        const navBtn = document.querySelector(`.nav-btn[data-page="${targetNav}"]`) || document.querySelector('.nav-btn[data-page="lobby"]');
        if (navBtn) updateActiveNav(navBtn);
        handleLobbyMusicState();
        return;
    }

    if (currentUser) {
        // If the user is in an active game match, resume game
        if (privateActive || (hash === '#page-play' && window.currentRoomId) || activePageId === 'page-play') {
            showPage('page-play');
            const playBtn = document.querySelector('.nav-btn[data-page="play"]');
            if (playBtn) updateActiveNav(playBtn);
        } else {
            if (window.location.hash && window.location.hash !== '#page-login' && window.location.hash !== '#page-play' && window.location.hash !== '#page-lobby') {
                try {
                    history.replaceState(null, null, '#page-lobby');
                } catch(e) {}
            }
            const gatewayBtn = document.getElementById('btn-enter-lobby-gateway');
            const loginGwBtn = document.getElementById('btn-login-gateway');
            const spinnerCont = document.getElementById('loading-spinner-container');
            const gatewayCont = document.getElementById('loading-gateway-container');

            if (gatewayBtn && gatewayCont) {
                // Ensure gateway container is active and visible
                showPage('page-loading');
                if (spinnerCont) spinnerCont.style.display = 'none';
                gatewayCont.style.display = 'flex';
                document.body.classList.remove('loading-active');
                handleLobbyMusicState();

                // Authenticated: Gateway button always displays ENTER LOBBY
                gatewayBtn.style.display = '';
                gatewayBtn.textContent = 'ENTER LOBBY';
                if (loginGwBtn) loginGwBtn.style.display = 'none';

                attach3DGatewayButtonInteractions(gatewayBtn, executeGatewayTransition);
                if (loginGwBtn) {
                    attach3DGatewayButtonInteractions(loginGwBtn, executeLoginGatewayTransition);
                }
            } else {
                // Fallback if elements not in DOM
                showPage('page-lobby');
                const lobbyBtn = document.querySelector('.nav-btn[data-page="lobby"]');
                if (lobbyBtn) updateActiveNav(lobbyBtn);
                handleLobbyMusicState();
                if (hash === '#page-login') {
                    history.replaceState(null, null, '#page-lobby');
                }
            }
        }
    } else {
        const curActiveEl = document.querySelector('.page.active');
        const curActiveId = curActiveEl ? curActiveEl.id : '';
        // If user already clicked LOGIN or navigated to page-login, retain login view
        if (window.currentPageId === 'page-login' || window.location.hash === '#page-login' || curActiveId === 'page-login') {
            console.log('[app.js] User on or transitioning to page-login; retaining active login view.');
            showPage('page-login');
            const loginNavBtn = document.querySelector('.nav-btn[data-page="login"]');
            if (loginNavBtn) updateActiveNav(loginNavBtn);
            return;
        }

        // UNAUTHENTICATED: Show explicit public page if requested by hash, otherwise preserve Gateway Screen
        if (hash === '#page-leaderboards') {
            showPage('page-leaderboards');
            const lbBtn = document.querySelector('.nav-btn[data-page="leaderboards"]');
            if (lbBtn) updateActiveNav(lbBtn);
        } else {
            // Unauthenticated on root / entry: keep them on page-loading
            const gatewayBtn = document.getElementById('btn-enter-lobby-gateway');
            const loginGwBtn = document.getElementById('btn-login-gateway');
            const gatewayCont = document.getElementById('loading-gateway-container');
            const spinnerCont = document.getElementById('loading-spinner-container');
            if (gatewayCont) {
                showPage('page-loading');
                if (spinnerCont) spinnerCont.style.display = 'none';
                gatewayCont.style.display = 'flex';
                document.body.classList.remove('loading-active');
                handleLobbyMusicState();

                if (gatewayBtn) gatewayBtn.style.display = 'none';
                if (loginGwBtn) {
                    loginGwBtn.style.display = '';
                    loginGwBtn.textContent = 'LOGIN';
                    attach3DGatewayButtonInteractions(loginGwBtn, executeLoginGatewayTransition);
                }
            } else {
                showPage('page-login');
            }
        }

        // Only clear if we aren't in a special match and reached this fallback
        if (!tournamentActive && !privateActive) {
            localStorage.removeItem('tournament_play_active');
            localStorage.removeItem('private_match_active');
        }
    }

    fetchUserCount(); // Fetch user count for login page
});

async function fetchUserCount() {
    try {
        const res = await fetch('/api/stats/user_count');
        const data = await res.json();
        const el = document.getElementById('total-user-count');
        if (el && data.count !== undefined) {
            const online = data.online_count || 0;
            el.textContent = `Join ${data.count} registered and ${online} online players!`;
        }
    } catch (e) {
        console.warn('Failed to fetch user count', e);
    }
}


// ==========================================
// LobbyMusicEngine: Unified Single-Stream Playback
// ==========================================
class LobbyMusicEngine {
    constructor() {
        this.isPlaying = false;
        this._pendingPlay = false;
        this._volume = 0.5;
        this._initAudioElement();
    }

    _initAudioElement() {
        const audio = document.getElementById('lobby-music');
        if (audio) {
            audio.loop = true;
            audio.volume = this._volume;
            audio.muted = false;
        }
    }

    isLobbyOrGatewayActive() {
        const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
        const onPlay = (activePage === 'page-play') ||
                       !!window._isEnteringRoom ||
                       !!window._isCreatingRoom ||
                       (activePage !== 'page-lobby' && activePage !== 'page-loading' && (
                           (document.getElementById('page-play')?.classList.contains('active')) ||
                           document.body.classList.contains('play-active')
                       ));
        if (onPlay) return false;
        const onGateway = (activePage === 'page-loading') || (!activePage && document.getElementById('page-loading')?.classList.contains('active'));
        const onLobby = (activePage === 'page-lobby') || (!activePage && document.getElementById('page-lobby')?.classList.contains('active')) || onGateway;
        const howToPlayModal = document.getElementById('modal-howtoplay');
        const howToPlayOpen = howToPlayModal && !howToPlayModal.classList.contains('hidden');
        return Boolean(onLobby && !howToPlayOpen);
    }

    isActuallyPlaying() {
        const audio = document.getElementById('lobby-music');
        if (audio && !audio.paused && !audio.muted && audio.currentTime > 0) {
            return true;
        }
        return false;
    }

    play() {
        if (!this.isLobbyOrGatewayActive()) {
            this.pause();
            return;
        }

        // Respect user lobby_music setting
        if (window.userSettings && window.userSettings.lobby_music === false) {
            this.pause();
            return;
        }

        const audio = document.getElementById('lobby-music');
        if (!audio) return;

        // If already playing smoothly, preserve continuous unbroken playback without restarting (no hiccups, no double start)
        if (!audio.paused && audio.currentTime > 0) {
            this.isPlaying = true;
            return;
        }

        audio.volume = this._volume;
        audio.loop = true;
        audio.muted = false;
        const playPromise = audio.play();
        if (playPromise !== undefined) {
            playPromise.then(() => {
                this.isPlaying = true;
                if (typeof removeInteractionListeners === 'function') {
                    removeInteractionListeners();
                }
            }).catch(err => {
                this._pendingPlay = true;
                console.warn('[LobbyMusicEngine] Autoplay deferred until user gesture:', err);
            });
        }
    }

    pause() {
        this.isPlaying = false;
        this._pendingPlay = false;
        const audio = document.getElementById('lobby-music');
        if (audio && !audio.paused) {
            try { audio.pause(); } catch(e) {}
        }
    }

    setVolume(vol) {
        this._volume = Math.max(0, Math.min(1, vol));
        const audio = document.getElementById('lobby-music');
        if (audio) {
            try { audio.volume = this._volume; } catch(e) {}
        }
    }
}

// Global engine singleton
window.lobbyMusicEngine = new LobbyMusicEngine();

// Helper to play lobby music safely across all platforms (Safari, iOS, Chrome, Firefox, desktops, mobile).
function playLobbyMusicHelper(lobbyMusic, onSuccess) {
    if (!window.lobbyMusicEngine) {
        window.lobbyMusicEngine = new LobbyMusicEngine();
    }
    window.lobbyMusicEngine.play();
    if (onSuccess) onSuccess();
}

// Helper to start/stop music based on Page AND Setting
function handleLobbyMusicState() {
    console.log('[LobbyMusic] handleLobbyMusicState() triggered.');
    if (!window.lobbyMusicEngine) {
        window.lobbyMusicEngine = new LobbyMusicEngine();
    }

    const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
    const onGateway = (activePage === 'page-loading');
    const onLobby = window.lobbyMusicEngine.isLobbyOrGatewayActive();
    const onPlay = (activePage === 'page-play');
    const inGameRoom = onPlay || !!window._isEnteringRoom || !!window._isCreatingRoom;
    const lobbyMusicSetting = (!window.userSettings || window.userSettings.lobby_music !== false);
    
    // Play lobby music when on gateway screen, in lobby, or transitioning into lobby
    const shouldPlay = onLobby && !inGameRoom && lobbyMusicSetting;

    console.log('[LobbyMusic] State assessment:', {
        activePage,
        onLobby,
        onGateway,
        inGameRoom,
        lobbyMusicSetting,
        shouldPlay,
        isPlaying: window.lobbyMusicEngine.isPlaying
    });

    if (shouldPlay) {
        window.lobbyMusicEngine.play();
        if (window.lobbyMusicEngine.isActuallyPlaying() && typeof removeInteractionListeners === 'function') {
            removeInteractionListeners();
        }
    } else {
        console.log('[LobbyMusic] shouldPlay is false (not on Main Lobby), ensuring audio is paused.');
        window.lobbyMusicEngine.pause();
    }
}

// Modern Browser Autoplay bypass helpers
function playMusicOnFirstInteraction(e) {
    if (!window.lobbyMusicEngine) {
        window.lobbyMusicEngine = new LobbyMusicEngine();
    }
    const target = (e && e.target && typeof e.target.closest === 'function') ? e.target : null;
    const isClickingLobbyBtn = Boolean(
        target && (
            target.closest('.nav-btn[data-page="lobby"]') ||
            target.closest('#return-lobby-btn') ||
            target.closest('#btn-enter-lobby-gateway') ||
            target.closest('#gateway-housing')
        )
    );
    const isClickingNonLobbyNav = Boolean(
        target && (
            target.closest('.nav-btn:not([data-page="lobby"])') ||
            target.closest('#btn-login-gateway') ||
            target.closest('.game-btn, .acc-btn, .fcfs-btn, .split-btn')
        )
    );

    const onLobby = (isClickingLobbyBtn || window.lobbyMusicEngine.isLobbyOrGatewayActive()) && !isClickingNonLobbyNav;
    const activePage = window.currentPageId || (document.querySelector('.page.active')?.id);
    const onPlay = (activePage === 'page-play') && !isClickingLobbyBtn;
    const inGameRoom = onPlay || !!window._isEnteringRoom || !!window._isCreatingRoom;
    const lobbyMusicSetting = (!window.userSettings || window.userSettings.lobby_music !== false);
    
    const shouldPlay = onLobby && !inGameRoom && lobbyMusicSetting;

    if (shouldPlay) {
        if (isClickingLobbyBtn && window.lobbyMusicEngine.ctx && typeof window.lobbyMusicEngine.ctx.resume === 'function') {
            try { window.lobbyMusicEngine.ctx.resume().catch(() => {}); } catch (_) {}
        }
        if (window.lobbyMusicEngine.isLobbyOrGatewayActive()) {
            window.lobbyMusicEngine.play();
            if (window.lobbyMusicEngine.isActuallyPlaying()) {
                removeInteractionListeners();
            }
        }
    } else {
        if (inGameRoom) {
            removeInteractionListeners();
        }
        if (window.lobbyMusicEngine && !isClickingLobbyBtn) {
            window.lobbyMusicEngine.pause();
        }
    }
}

const GESTURE_AUDIO_EVENTS = ['pointerdown', 'touchstart', 'keydown'];

function removeInteractionListeners() {
    GESTURE_AUDIO_EVENTS.forEach(evt => {
        document.removeEventListener(evt, playMusicOnFirstInteraction, { capture: true });
        window.removeEventListener(evt, playMusicOnFirstInteraction, { capture: true });
    });
}

function setupFirstInteractionMusic() {
    GESTURE_AUDIO_EVENTS.forEach(evt => {
        document.addEventListener(evt, playMusicOnFirstInteraction, { capture: true, passive: true });
    });
}

window.playLobbyMusicHelper = playLobbyMusicHelper;
window.handleLobbyMusicState = handleLobbyMusicState;
window.setupFirstInteractionMusic = setupFirstInteractionMusic;

// Setup contact form submission
function setupContactForm() {
    const contactForm = document.getElementById('contact-form');
    if (!contactForm) return;

    contactForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const email = document.getElementById('contact-user-email').value;
        const message = document.getElementById('contact-message').value;
        const statusEl = document.getElementById('contact-status');
        const submitBtn = contactForm.querySelector('.submit-contact-btn');

        // Reset status
        statusEl.textContent = 'Sending...';
        statusEl.className = 'contact-status';
        submitBtn.disabled = true;

        try {
            const response = await fetch('/api/contact', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ email, message })
            });

            const data = await response.json();

            if (data.success) {
                statusEl.textContent = 'Message sent! We\'ll get back to you soon.';
                statusEl.className = 'contact-status success';
                contactForm.reset();
            } else {
                statusEl.textContent = data.error || 'Failed to send message.';
                statusEl.className = 'contact-status error';
            }
        } catch (error) {
            console.error('Contact error:', error);
            statusEl.textContent = 'An error occurred. Please try again later.';
            statusEl.className = 'contact-status error';
        } finally {
            submitBtn.disabled = false;
        }
    });
}

// Check if user is already logged in
async function checkSession() {
    try {
        let response = await fetchWithTimeout('/api/session', {}, 3500);
        let data = await response.json();

        const isLoggedOutExplicitly = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
        const storedUsername = localStorage.getItem('morpheme_username');
        const storedToken = localStorage.getItem('morpheme_auth_token');
        const cookieMismatch = Boolean(
            data.authenticated &&
            storedUsername &&
            storedToken &&
            data.username &&
            String(data.username).toLowerCase() !== String(storedUsername).toLowerCase()
        );

        if (isLoggedOutExplicitly) {
            // User explicitly logged out — respect logout intent unconditionally.
            if (data.authenticated) {
                // Server session was still active; kill it now
                try {
                    await fetch('/api/logout', { method: 'POST', credentials: 'include' });
                } catch (e) {}
            }
            currentUser = null;
            window.currentUser = null;
            window.currentUserIsGuest = false;
            window.currentUserIsMod = false;
            try { localStorage.removeItem('morpheme_is_mod'); } catch (e) {}
            localStorage.removeItem('morpheme_logged_in');
            localStorage.removeItem('morpheme_username');
            localStorage.removeItem('morpheme_auth_token');
            updateAuthUI();
            return;
        } else if (data.authenticated && !cookieMismatch) {
            sessionStorage.removeItem('morpheme_logged_out');
            localStorage.removeItem('morpheme_logged_out');
        } else if (!data.authenticated || cookieMismatch) {
            // Not logged out intentionally, but no server session or stale WebView cookie — try auto-login
            const token = storedToken;
            if (token) {
                console.info('[Auth] Session empty. Attempting auto-login via stored token...');
                try {
                    const autoLoginRes = await fetchWithTimeout('/api/auth/auto-login', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ auth_token: token })
                    }, 3500);
                    const autoLoginData = await autoLoginRes.json();
                    if (autoLoginData.success) {
                        console.info('[Auth] Auto-login succeeded.');
                        data = {
                            authenticated: true,
                            username: autoLoginData.username,
                            email: autoLoginData.email,
                            rating: autoLoginData.rating,
                            is_guest: Boolean(autoLoginData.is_guest),
                            is_mod: autoLoginData.is_mod
                        };
                    } else {
                        console.warn('[Auth] Auto-login failed:', autoLoginData.error);
                        localStorage.removeItem('morpheme_auth_token');
                    }
                } catch (e) {
                    console.error('[Auth] Auto-login error:', e);
                }
            }
        }

        if (data.authenticated) {
            localStorage.setItem('morpheme_logged_in', 'true');
            currentUser = data.username;
            window.currentUser = currentUser;  // Expose globally
            currentUserEmail = data.email;
            window.currentUserEmail = currentUserEmail;
            window.currentUserIsGuest = data.is_guest; // Store guest status
            window.currentUserIsMod = Boolean(data.is_mod); // Store mod status
            try { localStorage.setItem('morpheme_is_mod', data.is_mod ? 'true' : 'false'); } catch (e) {}
            localStorage.setItem('morpheme_username', currentUser);
            if (data.user_id) {
                window.currentUserId = data.user_id;
                try { localStorage.setItem('morpheme_user_id', String(data.user_id)); } catch (e) {}
            }

            window.lastPlayerRating = data.rating;
            window.currentUserRating = data.rating;
            updateAuthUI(data.rating); // Update UI for logged in state

            if (typeof Forum !== 'undefined' && typeof Forum.loadFriends === 'function') {
                Forum.loadFriends(true);
            }

            // Check and sync timeout state immediately
            if (typeof window.syncLobbyTimeoutState === 'function') {
                window.syncLobbyTimeoutState().catch(function() {});
            }

            if (data.is_mod && typeof checkModStatus === 'function') {
                checkModStatus();
            }

            // LOAD ALL SETTINGS
            if (window.loadSettings) {
                window.loadSettings();
            } else {
                console.warn('[app.js] window.loadSettings not available yet');
            }

            // NEW: Check if user is already in a room
            try {
                const roomRes = await fetchWithTimeout('/api/user/current-room', {}, 4000);
                const roomData = await roomRes.json();
                if (roomData && roomData.room_id) {
                    console.log('Session Check: User is currently in room:', roomData.room_id);
                    window.currentRoomId = roomData.room_id;
                    const playBtn = document.getElementById('play-btn');
                    if (playBtn) {
                        playBtn.disabled = false;
                        playBtn.title = "";
                    }
                }
                // Update tool states based on room status
                if (typeof window.updateManualToolState === 'function') {
                    window.updateManualToolState();
                }

                // NEW: Load private matches instantly
                if (typeof window.loadPrivateMatches === 'function') {
                    window.loadPrivateMatches();
                }
            } catch (e) { console.warn('Error checking current room', e); }

        } else if (!currentUser && !window.currentUser) {
            currentUser = null;
            window.currentUser = null;
            window.currentUserIsGuest = false;
            window.currentUserIsMod = false;
            try { localStorage.removeItem('morpheme_is_mod'); } catch (e) {}
            localStorage.removeItem('morpheme_logged_in');
            localStorage.removeItem('morpheme_username');
            localStorage.removeItem('morpheme_auth_token');
            updateAuthUI();
        }
    } catch (error) {
        console.warn('[Auth] Session check failed (server may be restarting):', error.message || error);
        try { if (typeof updateAuthUI === 'function') updateAuthUI(); } catch (_) {}
    }
}

// Setup navigation
async function checkTournamentTurn() {
    if (!currentUser || window.currentUserIsGuest) return;
    if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
    try {
        const res = await fetch('/api/tournament/status');
        const data = await res.json();
        const btn = document.getElementById('nav-tournaments-btn');

        if (btn) {
            if (data.user_status && data.user_status.has_turn) {
                btn.classList.add('has-turn');
                btn.classList.remove('has-signup');
            } else {
                btn.classList.remove('has-turn');
                if (data.status === 'signup' && (!data.user_status || data.user_status.status === 'not_joined')) {
                    btn.classList.add('has-signup');
                } else {
                    btn.classList.remove('has-signup');
                }
            }
        }
    } catch (e) { }
}
window.checkTournamentTurn = checkTournamentTurn;

// Check initially (500ms) and periodically every 4s for instant turn green button and Forum gold responder notification flashing
setTimeout(() => {
    if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
    checkTournamentTurn();
    checkForumActivity();
}, 500);
setInterval(() => {
    if (document.hidden) return;
    if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
    checkTournamentTurn();
    checkForumActivity();
}, 4000);

window.addEventListener('focus', () => {
    if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
    checkTournamentTurn();
    checkForumActivity();
});
document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
        if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
        checkTournamentTurn();
        checkForumActivity();
    }
});

async function checkForumActivity() {
    if (!currentUser || window.currentUserIsGuest) {
        const btn = document.getElementById('btn-forums');
        if (btn) btn.classList.remove('has-new');
        const respTab = document.querySelector('.forum-responders-tab');
        if (respTab) respTab.classList.remove('has-new');
        return;
    }
    if ((typeof isOnPlayPage === 'function' && isOnPlayPage()) || window.currentRoomId) return;
    try {
        const res = await fetch('/api/forum/responders/status', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const btn = document.getElementById('btn-forums');
        const respTab = document.querySelector('.forum-responders-tab');

        if (data.has_new) {
            if (btn) btn.classList.add('has-new');
            if (typeof Forum !== 'undefined') Forum.hasNewResponders = true;
            if (respTab) {
                respTab.classList.add('has-new');
            }
        } else {
            if (btn) btn.classList.remove('has-new');
            if (typeof Forum !== 'undefined') Forum.hasNewResponders = false;
            if (respTab) respTab.classList.remove('has-new');
        }
    } catch (e) {
        console.warn('[Forum] Responder activity check failed', e);
    }
}
window.checkForumActivity = checkForumActivity;

function filterCubeOnMobile() {
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    if (!isMobile) return;

    console.log('[Mobile] Mobile device detected. Filtering out Cube/3D game options.');

    // 1. Hide the Lobby 3D game matrix completely
    const matrix3D = document.querySelector('.matrix-3d');
    if (matrix3D) {
        matrix3D.style.display = 'none';
    }

    // 2. Remove the 3x3x3 option from Solo & Friends dropdown in Lobby
    const sfConfigDims = document.getElementById('sf-config-dims');
    if (sfConfigDims) {
        const cubeOption = sfConfigDims.querySelector('option[value="3x3x3"]');
        if (cubeOption) {
            cubeOption.remove();
        }
    }

    // 3. Remove 3x3x3 option from rankings/leaderboard filter dropdown
    const rankingsFilterDims = document.getElementById('rankings-filter-dims');
    if (rankingsFilterDims) {
        const cubeOption = rankingsFilterDims.querySelector('option[value="3x3x3"]');
        if (cubeOption) {
            cubeOption.remove();
        }
    }
}
window.filterCubeOnMobile = filterCubeOnMobile;

function adjustLobbyLayoutForDevice() {
    const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
    const soloFriends = document.getElementById('mobile-panel-solo');
    const lobbyGrid = document.querySelector('.lobby-grid');
    const gameTypesPanel = document.getElementById('mobile-panel-main');
    
    if (!soloFriends || !lobbyGrid || !gameTypesPanel) return;
    
    if (isMobile) {
        // MOBILE CAROUSEL: Solo must be a direct sibling of lobbyGrid, positioned to the LEFT of Game Types (Main)
        if (soloFriends.parentNode !== lobbyGrid) {
            console.log('[Layout] Moving Solo panel to the start of lobby-grid for mobile carousel.');
            lobbyGrid.insertBefore(soloFriends, gameTypesPanel);
        }
    } else {
        // DESKTOP GRID: Solo must be nested INSIDE Game Types so they share the same box/scroll region
        if (soloFriends.parentNode !== gameTypesPanel) {
            console.log('[Layout] Restoring Solo panel inside game-types-panel for desktop view.');
            gameTypesPanel.appendChild(soloFriends);
        }
    }
}
window.adjustLobbyLayoutForDevice = adjustLobbyLayoutForDevice;

// Setup responsive window resize listener to dynamically reposition panels
window.addEventListener('resize', () => {
    if (typeof adjustLobbyLayoutForDevice === 'function') {
        adjustLobbyLayoutForDevice();
    }
});

function setupMobileHeaderSwipe() {
    // Single-panel stacked layout on mobile: swipe-and-snap gesture is not needed
    if (window.innerWidth <= 900) return;

    const logo = document.querySelector('.logo');
    const header = document.querySelector('.header');
    
    if (!logo || !header) return;
    
    let startX = 0;
    let startY = 0;
    
    logo.addEventListener('touchstart', (e) => {
        startX = e.touches[0].clientX;
        startY = e.touches[0].clientY;
    }, { passive: true });
    
    logo.addEventListener('touchend', (e) => {
        const diffX = e.changedTouches[0].clientX - startX;
        const diffY = e.changedTouches[0].clientY - startY;
        
        // Detect horizontal swipe left (threshold of 30px)
        if (diffX < -30 && Math.abs(diffX) > Math.abs(diffY)) {
            console.log('[Swipe] Swiped left on logo. Revealing navigation menu.');
            header.scrollTo({
                left: header.clientWidth,
                behavior: 'smooth'
            });
        }
    }, { passive: true });
    
    // Also, if they swipe right on the nav bar, allow them to swipe back to the logo!
    const nav = document.querySelector('.nav');
    if (nav) {
        nav.addEventListener('touchstart', (e) => {
            startX = e.touches[0].clientX;
            startY = e.touches[0].clientY;
        }, { passive: true });
        
        nav.addEventListener('touchend', (e) => {
            const diffX = e.changedTouches[0].clientX - startX;
            const diffY = e.changedTouches[0].clientY - startY;
            
            // Detect horizontal swipe right (threshold of 30px)
            if (diffX > 30 && Math.abs(diffX) > Math.abs(diffY)) {
                // Only swipe back if they are scrolled to the nav menu start
                if (header.scrollLeft > 50) {
                    console.log('[Swipe] Swiped right on nav. Showing logo.');
                    header.scrollTo({
                        left: 0,
                        behavior: 'smooth'
                    });
                }
            }
        }, { passive: true });
    }
}
window.setupMobileHeaderSwipe = setupMobileHeaderSwipe;

// Note: Private Match polling is handled via loadPrivateMatches in private_matches.js

function setupNavigation() {
    const navButtons = document.querySelectorAll('.nav-btn');
    console.log(`[setupNavigation] Initializing ${navButtons.length} buttons.`);
    
    navButtons.forEach(btn => {
        if (btn.dataset.page === 'lobby') {
            const preWakeLobbyAudio = () => {
                if (window.isTournamentPlay || window.isPrivateMatchPlay) return;
                if (!window.userSettings || window.userSettings.lobby_music !== false) {
                    if (window.lobbyMusicEngine && window.lobbyMusicEngine.ctx && typeof window.lobbyMusicEngine.ctx.resume === 'function') {
                        try { window.lobbyMusicEngine.ctx.resume().catch(() => {}); } catch (_) {}
                    }
                }
            };
            btn.addEventListener('pointerdown', preWakeLobbyAudio, { passive: true });
            btn.addEventListener('touchstart', preWakeLobbyAudio, { passive: true });
            btn.addEventListener('mousedown', preWakeLobbyAudio, { passive: true });
        }

        btn.addEventListener('click', async (e) => {
            if (window.currentPageId === 'page-login' || document.body.classList.contains('login-active')) {
                e.preventDefault();
                e.stopImmediatePropagation();
                return;
            }

            const pageTarget = btn.dataset.page;
            console.log(`[setupNavigation] Clicked Target: ${pageTarget}`);
            
            if (btn.disabled) return;

            // Handle Modals (Not Pages)
            if (pageTarget === 'howtoplay') {
                if (typeof window.leaveLobbyPresence === 'function') {
                    window.leaveLobbyPresence();
                }
                if (window.lobbyMusicEngine) {
                    window.lobbyMusicEngine.pause();
                }
                const modal = document.getElementById('modal-howtoplay');
                if (modal) {
                    modal.classList.add('forced-show');
                    modal.classList.remove('hidden');
                    if (window.loadFAQUserCounts) window.loadFAQUserCounts();
                    if (window.loadFAQDictionaryStats) window.loadFAQDictionaryStats();
                }
                return;
            }

            // If modal-howtoplay was open, close it
            const htpModal = document.getElementById('modal-howtoplay');
            if (htpModal && !htpModal.classList.contains('hidden')) {
                htpModal.classList.remove('forced-show');
                htpModal.classList.add('hidden');
            }

            // NAVIGATION GUARD FOR ACTIVE MATCHES
            if (window.isTournamentPlay) {
                const confirmLeave = confirm("Leaving mid-round will end your tournament turn and record a score of 0. Are you sure?");
                if (!confirmLeave) return;
                try { await fetch('/api/tournament/forfeit', { method: 'POST' }); } catch (e) { }
                if (window.exitTournamentPlay) window.exitTournamentPlay(pageTarget);
                return;
            }
            if (window.isPrivateMatchPlay) {
                const confirmLeave = confirm("Leaving mid-round will end your turn and submit your current words. Are you sure?");
                if (!confirmLeave) return;
                if (window.finishPrivateMatchTurn) {
                    await window.finishPrivateMatchTurn(pageTarget);
                }
                return;
            }

            // USER NAVIGATION LEAVE HARNESS: If navigating to lobby from another page, leave the current room
            // Execute synchronously up to the network beacon so showPage('page-lobby') and AudioContext.resume()
            // run inside the direct user click gesture without waiting on network latency.
            if (pageTarget === 'lobby') {
                const currentRid = (typeof window.getCurrentRoomId === 'function') ? window.getCurrentRoomId() : (window.currentRoomId || localStorage.getItem('last_joined_room'));
                if (window.leaveCurrentRoom && currentRid) {
                    console.log('[setupNavigation] Leaving current room on Lobby navigation click:', currentRid);
                    window.leaveCurrentRoom().catch(() => {});
                }
            } else {
                if (typeof window.leaveLobbyPresence === 'function') {
                    window.leaveLobbyPresence();
                }
            }

            if (pageTarget === 'play') {
                if (window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out)) {
                    if (typeof window.showTimeoutBanModal === 'function') {
                        window.showTimeoutBanModal(window._userTimeoutInfo);
                    } else if (typeof window.checkAccountTimeoutAndAlert === 'function') {
                        window.checkAccountTimeoutAndAlert();
                    }
                    return;
                }
                if (typeof window.checkAccountTimeoutAndAlert === 'function' && await window.checkAccountTimeoutAndAlert()) {
                    return;
                }
            }

            // Default Page Navigation
            const pageId = 'page-' + pageTarget;
            if (pageTarget === 'tools' && typeof window.resetToolsTab === 'function') {
                window.resetToolsTab(true);
            } else if (pageTarget === 'mods' && typeof window.resetModsTab === 'function') {
                window.resetModsTab(true);
            } else if (pageTarget === 'settings' && typeof window.resetSettingsTab === 'function') {
                window.resetSettingsTab(true);
            } else if (pageTarget === 'forums' && typeof window.resetForumTab === 'function') {
                window.resetForumTab(true);
            }
            showPage(pageId);
            updateActiveNav(btn);

            if (pageTarget === 'profile' && window.currentUser) {
                if (typeof window.performProfileSearch === 'function') {
                    window.performProfileSearch(window.currentUser);
                }
            }
        });
    });
}

function setupStoreTabs() {
    const tabs = document.querySelectorAll('.store-tab');
    if (tabs.length === 0) return;

    tabs.forEach(tab => {
        // Remove old listeners to avoid duplicates
        const newTab = tab.cloneNode(true);
        tab.parentNode.replaceChild(newTab, tab);

        newTab.addEventListener('click', () => {
            document.querySelectorAll('.store-tab').forEach(t => t.classList.remove('active'));
            newTab.classList.add('active');
            const category = newTab.getAttribute('data-category');
            
            // Filter items
            document.querySelectorAll('.store-item').forEach(item => {
                if (item.getAttribute('data-category') === category) {
                    item.style.display = 'flex';
                } else {
                    item.style.display = 'none';
                }
            });

            console.log('Switching store category to:', category);
        });
    });

    // Default to first active tab's category
    const activeTab = document.querySelector('.store-tab.active');
    if (activeTab) {
        const category = activeTab.getAttribute('data-category');
        document.querySelectorAll('.store-item').forEach(item => {
            if (item.getAttribute('data-category') === category) {
                item.style.display = 'flex';
            } else {
                item.style.display = 'none';
            }
        });
    }
}


function setupModalListeners() {
    const modal = document.getElementById('modal-howtoplay');
    const closeBtn = document.getElementById('close-howtoplay');

    if (modal && closeBtn) {
        const closeHowToPlay = () => {
            modal.classList.remove('forced-show');
            modal.classList.add('hidden');
            if (typeof handleLobbyMusicState === 'function') {
                handleLobbyMusicState();
            }
        };

        closeBtn.addEventListener('click', closeHowToPlay);

        // Close on escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && !modal.classList.contains('hidden')) {
                closeHowToPlay();
            }
        });

        // Close on click outside (optional, but nice)
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                closeHowToPlay();
            }
        });
    }

    // FAQ Category Jump Pills
    const faqCatPills = document.querySelectorAll('.faq-category-pill');
    faqCatPills.forEach(pill => {
        pill.addEventListener('click', () => {
            const targetId = pill.getAttribute('data-cat-target');
            const targetEl = document.getElementById(targetId);
            if (targetEl) {
                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });

    // FAQ Selector List Navigation
    const faqLinks = document.querySelectorAll('.faq-nav-link');
    faqLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            const targetId = link.getAttribute('data-target');
            const targetEl = document.getElementById(targetId);
            if (targetEl) {
                // Clear any previous highlights
                document.querySelectorAll('.faq-item.highlight-pulse').forEach(item => {
                    item.classList.remove('highlight-pulse');
                });
                
                // Scroll the target element into view within the modal content
                targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
                
                // Trigger reflow to restart animation, then add the pulsing glow class
                void targetEl.offsetWidth;
                targetEl.classList.add('highlight-pulse');
            }
        });
    });

    const genericModal = document.getElementById('generic-info-modal');
    const closeGenericBtn = document.getElementById('close-generic-modal');
    const genericOkBtn = document.getElementById('generic-modal-ok-btn');
    if (genericModal) {
        const closeModal = (e) => {
            if (e) {
                try { e.preventDefault(); e.stopPropagation(); } catch (err) {}
            }
            genericModal.classList.remove('forced-show');
            genericModal.classList.add('hidden');
            genericModal.style.display = 'none';
            window._hasPriorityModal = false; // Reset priority flag on close
        };
        if (closeGenericBtn) closeGenericBtn.onclick = closeModal;
        if (genericOkBtn) genericOkBtn.onclick = closeModal;
        genericModal.onclick = (e) => { 
            if (e.target === genericModal) closeModal(e); 
        };
    }

    // App-wide global OK button dismiss handler for any popup / modal
    document.addEventListener('click', function(e) {
        const target = e.target;
        if (!target) return;
        const isOkBtn = target.id === 'generic-modal-ok-btn' || 
                        (target.tagName === 'BUTTON' && target.textContent && target.textContent.trim().toUpperCase() === 'OK');
        if (isOkBtn) {
            const modal = target.closest('.modal-overlay, .modal-window, .modal, .modal-container, #generic-info-modal, #generic-confirm-modal, .overlay, .sf-modal');
            if (modal) {
                modal.classList.remove('forced-show');
                modal.classList.add('hidden');
                modal.style.display = 'none';
                window._hasPriorityModal = false;
            }
        }
    }, true);

    // Spinner Set modal trigger (Desktop header title, Mobile spinner label, and Parameter text)
    const gameParams = document.querySelector('.game-params');
    const headerTitleGroup = document.querySelector('.header-title-group');
    const spinnerLabel = document.querySelector('.spinner-set-label');
    const spinnerModal = document.getElementById('spinner-set-modal');

    const subanagramsSpinnerModal = document.getElementById('subanagrams-spinner-set-modal');

    if (spinnerModal || subanagramsSpinnerModal) {
        const openSpinnerModal = () => {
            const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
            if (isSubanagrams) {
                if (subanagramsSpinnerModal) subanagramsSpinnerModal.classList.remove('hidden');
                return;
            }
            if (spinnerModal) spinnerModal.classList.remove('hidden');
        };

        if (gameParams) {
            gameParams.addEventListener('click', openSpinnerModal);
        }
        if (headerTitleGroup) {
            headerTitleGroup.addEventListener('click', openSpinnerModal);
        }
        if (spinnerLabel) {
            spinnerLabel.addEventListener('click', openSpinnerModal);
        }

        // Escape key close support
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                if (spinnerModal && !spinnerModal.classList.contains('hidden')) {
                    spinnerModal.classList.add('hidden');
                }
                if (subanagramsSpinnerModal && !subanagramsSpinnerModal.classList.contains('hidden')) {
                    subanagramsSpinnerModal.classList.add('hidden');
                }
            }
        });
    }
}

function showPage(pageId) {
window.showPage = showPage;
    if (pageId === 'page-mods' && !window.currentUserIsMod) {
        console.warn('[Navigation] Unauthorized access to mods page. Redirecting to lobby.');
        pageId = 'page-lobby';
    }
    if (pageId === 'page-loading') {
        const isLoggedOut = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
        const gatewayPassed = (!isLoggedOut) && window._gatewayPassed;
        if (gatewayPassed) {
            console.warn('[Navigation] Gateway already passed. Preventing return to page-loading.');
            pageId = (window.currentPageId && window.currentPageId !== 'page-loading') ? window.currentPageId : 'page-lobby';
        }
    }
    if (pageId === 'page-play') {
        if (window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out)) {
            console.warn('[Navigation] User is timed out. Preventing navigation to page-play.');
            pageId = 'page-lobby';
            if (typeof window.showTimeoutBanModal === 'function') {
                window.showTimeoutBanModal(window._userTimeoutInfo);
            } else if (typeof window.checkAccountTimeoutAndAlert === 'function') {
                window.checkAccountTimeoutAndAlert();
            }
        } else if (!window.currentRoomId && !localStorage.getItem('last_joined_room') && !window._isEnteringRoom
                   && !localStorage.getItem('tournament_play_active') && !localStorage.getItem('private_match_active')) {
            console.warn('[Navigation] No active room found. Redirecting to lobby.');
            pageId = 'page-lobby';
        }
    }
    window.currentPageId = pageId;
    // Continuous fullscreen is preserved across all top menu tabs (Lobby, Play, Tools, Mods, Leaderboard, Settings, Profile, Forum)
    // to provide fast navigation without OS 'To exit full screen' prompts or bottom navigation bar jumps.
    if (pageId && pageId !== 'page-loading' && pageId !== 'page-login') {
        sessionStorage.setItem('morpheme_active_page', pageId);
        window._gatewayPassed = true;
        try { sessionStorage.removeItem('morpheme_gateway_passed'); } catch(e) {}
        const isLoggedOut = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
        const activeUser = isLoggedOut ? null : (currentUser || window.currentUser || localStorage.getItem('morpheme_username'));
        if (activeUser) {
            currentUser = activeUser;
            window.currentUser = activeUser;
            sessionStorage.removeItem('morpheme_logged_out');
            localStorage.removeItem('morpheme_logged_out');
            if (typeof updateAuthUI === 'function') {
                updateAuthUI();
            }
        }
    }

    if (pageId !== 'page-profile' && typeof window._flushPendingProfileSaves === 'function') {
        window._flushPendingProfileSaves();
    }

    // Prevent Google Password Manager / Android Autofill from offering saved passwords
    // on non-auth textboxes by detaching the login/signup forms from the DOM outside Login
    // and disabling native Android Autofill on all non-login pages.
    const isLogin = (pageId === 'page-login');
    window._detachedAuthForms = window._detachedAuthForms || [];
    if (isLogin) {
        if (window._detachedAuthForms.length > 0) {
            window._detachedAuthForms.forEach(entry => {
                if (entry.node && entry.parent && !entry.node.parentNode) {
                    if (entry.nextSibling && entry.nextSibling.parentNode === entry.parent) {
                        entry.parent.insertBefore(entry.node, entry.nextSibling);
                    } else {
                        entry.parent.appendChild(entry.node);
                    }
                }
            });
            window._detachedAuthForms = [];
        }
    } else {
        ['signin-form', 'signup-form'].forEach(formId => {
            const formEl = document.getElementById(formId);
            if (formEl && formEl.parentNode) {
                window._detachedAuthForms.push({
                    node: formEl,
                    parent: formEl.parentNode,
                    nextSibling: formEl.nextSibling
                });
                formEl.parentNode.removeChild(formEl);
            }
        });
    }
    const signinUser = document.getElementById('signin-username');
    if (signinUser) signinUser.setAttribute('autocomplete', isLogin ? 'username' : 'off');
    ['signin-password', 'signup-password', 'signup-password-confirm'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.type = isLogin ? 'password' : 'text';
            el.setAttribute('autocomplete', isLogin ? (id === 'signin-password' ? 'current-password' : 'new-password') : 'off');
        }
    });
    ['pwd-current', 'pwd-new', 'pwd-confirm'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.type = (pageId === 'page-settings') ? 'password' : 'text';
            el.setAttribute('autocomplete', 'off');
        }
    });
    if (window.MorphemeAudioBridge && window.MorphemeAudioBridge.postMessage) {
        try {
            window.MorphemeAudioBridge.postMessage(JSON.stringify({
                action: 'setAutofillEnabled',
                enabled: isLogin
            }));
        } catch (e) {}
    }

    if (pageId === 'page-login') {
        const loginInputs = document.querySelectorAll('#page-login input, #page-login select, #page-login button');
        loginInputs.forEach(el => {
            if (el.id !== 'signup-submit-btn') el.disabled = false;
        });
        if (typeof window.refreshCaptchas === 'function') {
            window.refreshCaptchas();
        }
        if (typeof fetchUserCount === 'function') {
            fetchUserCount();
        }
        if (!currentUser) {
            const ud = document.getElementById('user-display');
            if (ud) {
                ud.classList.add('hidden');
                ud.style.display = 'none';
            }
            const un = document.getElementById('username-display');
            if (un) un.textContent = '';
        }
    } else {
        const loginInputs = document.querySelectorAll('#page-login input, #page-login select, #page-login button');
        loginInputs.forEach(el => el.disabled = true);
    }

    // Intercept leaving tournament play mid-round
    if (pageId !== 'page-play' && window.isTournamentPlay && localStorage.getItem('tournament_play_active')) {
        if (typeof window.finishTournamentTurn === 'function') {
            const targetPageName = pageId.replace('page-', '');
            console.log('[Navigation] Finalizing tournament turn because user navigated away mid-round to:', targetPageName);
            window.isTournamentPlay = false; // Prevent recursion
            window.finishTournamentTurn(targetPageName);
            return;
        }
    }

    if (pageId !== 'page-play' && !window._isEnteringRoom && !window._isCreatingRoom && !window._isStartingSoloMatch && window.hideLoadingOverlay) {
        window.hideLoadingOverlay();
    }
    // 0. Synchronize URL Hash (for Reload/Navigation consistency)
    if (pageId === 'page-loading' || pageId === 'page-login') {
        try {
            history.replaceState(null, null, window.location.pathname + window.location.search);
        } catch(e) {}
    } else if (window.location.hash !== "#" + pageId) {
        try {
            history.replaceState(null, null, "#" + pageId);
        } catch(e) {}
    }

    // Auto-hide modals/overlays when navigating pages (except active priority alert modals)
    const overlays = document.querySelectorAll('.modal-window, .mini-profile-overlay, .review-overlay, .overlay');
    overlays.forEach(o => {
        if (o.id === 'generic-info-modal' && window._hasPriorityModal) return;
        o.classList.remove('forced-show');
        o.classList.add('hidden');
    });

    // Synchronize body classes & layout before page reveal so no element displacements occur
    if (pageId === 'page-lobby') {
        document.body.classList.remove('loading-active');
        document.body.classList.add('lobby-active');
        if (typeof adjustLobbyLayoutForDevice === 'function') {
            adjustLobbyLayoutForDevice();
        }
        const isMob = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
        if (isMob) {
            const lobbyGrid = document.querySelector('.lobby-grid');
            const mainPanel = document.getElementById('mobile-panel-main');
            if (lobbyGrid && mainPanel) {
                const soloPanel = document.getElementById('mobile-panel-solo') || lobbyGrid.firstElementChild;
                const targetLeft = (mainPanel.offsetLeft > 0) ? mainPanel.offsetLeft : (soloPanel ? (soloPanel.offsetWidth || lobbyGrid.clientWidth) : lobbyGrid.clientWidth);
                if (targetLeft > 0) lobbyGrid.scrollLeft = targetLeft;
            }
        }
    }

    // 1. Update Page Visibility (Two-pass activation so there is never an empty frame exposing body)
    const allPages = document.querySelectorAll('.page');
    let targetPage = null;
    allPages.forEach(p => {
        if ((p.id === pageId) || (p.dataset && p.dataset.pageId === pageId.replace('page-', ''))) {
            targetPage = p;
        }
    });

    if (targetPage) {
        // Default immediately to blank content panel with side menus visible on all screen sizes
        if (targetPage.id === 'page-tools' && typeof window.resetToolsTab === 'function' && !window._navigatingViaDefPopup) {
            window.resetToolsTab(true);
        } else if (targetPage.id === 'page-mods' && typeof window.resetModsTab === 'function' && !window._navigatingViaDefPopup) {
            window.resetModsTab(true);
        } else if (targetPage.id === 'page-settings' && typeof window.resetSettingsTab === 'function' && !window._navigatingViaDefPopup) {
            window.resetSettingsTab(true);
        } else if (targetPage.id === 'page-forums' && typeof window.resetForumTab === 'function' && !window._navigatingViaDefPopup) {
            window.resetForumTab(true);
        }
        targetPage.classList.add('active');
        targetPage.style.display = (targetPage.id === 'page-lobby' || targetPage.id === 'page-profile' || targetPage.id === 'page-tools' || targetPage.id === 'page-settings' || targetPage.id === 'page-mods' || targetPage.id === 'page-forums') ? 'flex' : 'block';
        targetPage.style.opacity = '1';
        targetPage.style.visibility = 'visible';
        targetPage.scrollTop = 0;
        if (pageId !== 'page-play') {
            window.scrollTo(0, 0);
        }
        if (typeof updateTopMenuHeight === 'function') {
            updateTopMenuHeight();
        }
        if (targetPage.id === 'page-lobby') {
            const isMobSnap = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            const _snapLobbyMain = () => {
                if (!isMobSnap || window._lobbySnapCancelled || window._isUserTouching) return;
                if (window._currentLobbyPanel && window._currentLobbyPanel !== 'main') return;
                const lobbyGrid = document.querySelector('.lobby-grid');
                const mainPanel = document.getElementById('mobile-panel-main');
                if (lobbyGrid && mainPanel) {
                    const soloPanel = document.getElementById('mobile-panel-solo') || lobbyGrid.firstElementChild;
                    const targetLeft = (mainPanel.offsetLeft > 0) ? mainPanel.offsetLeft : (soloPanel ? (soloPanel.offsetWidth || lobbyGrid.clientWidth) : lobbyGrid.clientWidth);
                    if (targetLeft > 0) lobbyGrid.scrollLeft = targetLeft;
                }
            };
            _snapLobbyMain();
            requestAnimationFrame(() => {
                if (typeof updateTopMenuHeight === 'function') updateTopMenuHeight();
                _snapLobbyMain();
            });
            setTimeout(() => {
                if (typeof updateTopMenuHeight === 'function') updateTopMenuHeight();
                _snapLobbyMain();
            }, 150);
        }
        const layout = targetPage.querySelector('.tools-split-layout');
        if (layout && !window._navigatingViaDefPopup) {
            layout.scrollLeft = 0;
        }
    }

    allPages.forEach(page => {
        if (page !== targetPage) {
            page.classList.remove('active');
            page.style.display = 'none';
            // When leaving Tools, Mods, Settings, or Forums, immediately reset tab state so previous tab never flashes upon return (unless navigating via definition popup)
            if (!window._navigatingViaDefPopup) {
                if (page.id === 'page-tools' && typeof window.resetToolsTab === 'function') {
                    window.resetToolsTab(true);
                } else if (page.id === 'page-mods' && typeof window.resetModsTab === 'function') {
                    window.resetModsTab(true);
                } else if (page.id === 'page-settings' && typeof window.resetSettingsTab === 'function') {
                    window.resetSettingsTab(true);
                } else if (page.id === 'page-forums' && typeof window.resetForumTab === 'function') {
                    window.resetForumTab(true);
                    if (typeof Forum !== 'undefined' && typeof Forum.onLeave === 'function') {
                        Forum.onLeave();
                    }
                }
            }
        }
    });
    if (pageId !== 'page-loading') {
        document.body.classList.remove('loading-active');
        const pLoad = document.getElementById('page-loading');
        if (pLoad) {
            pLoad.classList.remove('active');
            pLoad.style.display = 'none';
        }
    }
    document.body.classList.toggle('lobby-active', pageId === 'page-lobby');
    document.body.classList.toggle('play-active', pageId === 'page-play');
    document.body.classList.toggle('tools-active', pageId === 'page-tools');
    document.body.classList.toggle('settings-active', pageId === 'page-settings');
    document.body.classList.toggle('mods-active', pageId === 'page-mods');
    document.body.classList.toggle('forums-active', pageId === 'page-forums');
    document.body.classList.toggle('login-active', pageId === 'page-login');
    const isMobileDevice = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (pageId === 'page-play') {
        if (isMobileDevice) {
            const hideHeaderOnMobile = () => {
                if (typeof window.hideGameRoomTopMenu === 'function') {
                    window.hideGameRoomTopMenu(true);
                } else {
                    const playPage = document.getElementById('page-play');
                    const headerH = playPage ? playPage.offsetTop : 0;
                    if (headerH > 0) window.scrollTo(0, headerH);
                }
            };
            hideHeaderOnMobile();
            requestAnimationFrame(hideHeaderOnMobile);
            setTimeout(hideHeaderOnMobile, 50);
            setTimeout(hideHeaderOnMobile, 150);
            setTimeout(hideHeaderOnMobile, 300);
        } else {
            // On desktops and laptops, default entry to a game room scrolled down to the very bottom
            const scrollBottomDesktop = () => {
                if (typeof window.scrollGameRoomToBottomDesktop === 'function') {
                    window.scrollGameRoomToBottomDesktop(true);
                } else {
                    const playPage = document.getElementById('page-play');
                    const topBar = document.getElementById('top-menu-bar') || document.querySelector('.header');
                    const headerH = topBar ? topBar.offsetHeight : (playPage ? playPage.offsetTop : 60);
                    const targetScroll = Math.max(
                        headerH,
                        (document.documentElement ? document.documentElement.scrollHeight : 0) - window.innerHeight,
                        (document.body ? document.body.scrollHeight : 0) - window.innerHeight,
                        headerH
                    );
                    window.scrollTo(0, targetScroll);
                    if (document.documentElement) document.documentElement.scrollTop = targetScroll;
                    if (document.body) document.body.scrollTop = targetScroll;
                }
            };
            scrollBottomDesktop();
            requestAnimationFrame(scrollBottomDesktop);
            setTimeout(scrollBottomDesktop, 50);
            setTimeout(scrollBottomDesktop, 150);
            setTimeout(scrollBottomDesktop, 300);
            setTimeout(scrollBottomDesktop, 600);
        }
    } else {
        window.scrollTo(0, 0);
        document.documentElement.scrollTop = 0;
        document.body.scrollTop = 0;
    }
    if (typeof handleLobbyMusicState === 'function') {
        handleLobbyMusicState();
    }

    if (pageId !== 'page-play') {
        if (window.BoardAudio && typeof window.BoardAudio.suspend === 'function') {
            window.BoardAudio.suspend();
        }
    } else {
        if (window.BoardAudio) {
            if (typeof window.BoardAudio.init === 'function') window.BoardAudio.init();
            if (typeof window.BoardAudio.resume === 'function') window.BoardAudio.resume();
        }
    }

    if (pageId === 'page-play') {
        if (typeof window.resetIdleTimer === 'function') window.resetIdleTimer();
        const chatInput = document.getElementById('chat-input');
        if (chatInput && !window.chatFocusTimeout) {
            if (chatInput.placeholder && chatInput.placeholder.startsWith('Chat disabled')) {
                chatInput.disabled = false;
                chatInput.placeholder = chatInput.getAttribute('data-original-placeholder') || 'Say Something...';
            }
            if (chatInput.value && chatInput.value.startsWith('Chat disabled')) {
                chatInput.value = '';
            }
        }
    }

    // Standardize: Rating color bar ONLY appears on the Play page (and hidden during tournament rounds and subanagrams)
    const isTournament = (pageId === 'page-play') && Boolean(window.isTournamentPlay || (typeof isTournamentPlay !== 'undefined' && isTournamentPlay) || localStorage.getItem('tournament_play_active') || document.body.classList.contains('is-tournament-round'));
    document.body.classList.toggle('is-tournament-round', !!isTournament);
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    const colorBar = document.getElementById('game-color-bar');
    if (colorBar) {
        if (pageId === 'page-play' && !isTournament && !isSubanagrams) {
            colorBar.style.removeProperty('display');
            colorBar.style.display = 'flex';
        } else {
            colorBar.style.setProperty('display', 'none', 'important');
        }
        if (pageId === 'page-play') {
            setTimeout(() => {
                if (typeof adjustPlayHeaderForDevice === 'function') {
                    adjustPlayHeaderForDevice();
                }
            }, 50);
        }
    }
    const headingEl = document.getElementById('players-heading');
    if (headingEl) {
        if (isTournament) {
            headingEl.style.setProperty('display', 'none', 'important');
        } else {
            headingEl.style.removeProperty('display');
        }
    }

    // NEW: Load Private Matches & snap to main Lobby window on mobile when entering Lobby
    if (pageId === 'page-lobby') {
        if (typeof window.initLobbyGuideState === 'function') {
            window.initLobbyGuideState();
        }
        window._currentLobbyPanel = 'main';
        // Reset navigation guards so the user can freely create/join rooms after returning to lobby
        window._userLeftRoom = false;
        window._isEnteringRoom = false;
        window._isCreatingRoom = false;

        // Cancel any pending lobby snap timers
        if (typeof window._clearLobbySnapTimers === 'function') {
            window._clearLobbySnapTimers();
        }
        window._lobbySnapTimers = window._lobbySnapTimers || [];

        const snapLobbyToMain = () => {
            if (window._lobbySnapCancelled) return;
            if (window._userIsTouchingLobbyGrid) return;
            if (window._currentLobbyPanel && window._currentLobbyPanel !== 'main') return;
            if (window.currentPageId && window.currentPageId !== 'page-lobby') return;
            const isMobile = (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) return;
            const mainPanel = document.getElementById('mobile-panel-main');
            const lobbyGrid = document.querySelector('.lobby-grid');
            if (!mainPanel || !lobbyGrid) return;
            const soloPanel = document.getElementById('mobile-panel-solo') || lobbyGrid.firstElementChild;
            const targetLeft = (mainPanel.offsetLeft > 0) ? mainPanel.offsetLeft : (soloPanel ? (soloPanel.offsetWidth || lobbyGrid.clientWidth) : lobbyGrid.clientWidth);

            // If already at or near main panel, done
            if (Math.abs(lobbyGrid.scrollLeft - targetLeft) <= 2) {
                window._lobbySnapToMainDone = true;
                return;
            }

            // If we already snapped to main once and user has moved away, do NOT fight user!
            if (window._lobbySnapToMainDone) {
                if (typeof window._clearLobbySnapTimers === 'function') {
                    window._clearLobbySnapTimers();
                }
                return;
            }

            if (targetLeft > 0) {
                lobbyGrid.scrollLeft = targetLeft;
                window._lobbySnapToMainDone = true;
            }
        };

        snapLobbyToMain();
        requestAnimationFrame(snapLobbyToMain);
        if (typeof window.resetLobbyButtons === 'function') {
            window.resetLobbyButtons();
        }
        if (typeof window.closeLobbyChatDrawer === 'function') {
            window.closeLobbyChatDrawer();
        }
        if (typeof window.loadPrivateMatches === 'function') {
            window.loadPrivateMatches();
        }
        if (typeof window.checkLobbyNotice === 'function' && !window._lobbyNoticeShownThisSession) {
            window.checkLobbyNotice();
        }
        if (typeof window.loadCurrentUserConfigRatings === 'function') {
            window.loadCurrentUserConfigRatings();
        }
        if (typeof window.fetchLobbyStats === 'function') {
            window.fetchLobbyStats('all');
        }
        if (typeof window.startStatsPolling === 'function') {
            window.startStatsPolling();
        }
        if (typeof window.fetchLobbyState === 'function') {
            window.fetchLobbyState();
        }
        if (typeof window.startLobbyChatPolling === 'function') {
            window.startLobbyChatPolling();
        }
    } else {
        if (typeof window.leaveLobbyPresence === 'function') {
            window.leaveLobbyPresence();
        } else if (typeof window.stopLobbyChatPolling === 'function') {
            window.stopLobbyChatPolling();
        }
    }

    if (pageId === 'page-mods') {
        if (typeof window.resetModsTab === 'function') {
            window.resetModsTab(true);
        }
        if (typeof window.loadAddedWordsConfig === 'function') {
            window.loadAddedWordsConfig();
        }
    }

    // NEW: Automatically update navigation button active state
    const pageName = pageId.replace('page-', '');
    const navBtn = document.querySelector(`.nav-btn[data-page="${pageName}"]`);
    if (navBtn) {
        updateActiveNav(navBtn);
    }

    // 2. Handle Game Polling
    if (pageId === 'page-play') {
        renderGameColorBar(); // Render the rating color bar
        if (window.startGamePolling) {
            window.startGamePolling();
        }

        // Trigger dynamic layout adjustment to fit board snugly on entry
        if (typeof window.checkBoardOverflow === 'function') {
            setTimeout(window.checkBoardOverflow, 50);
        }

        // Trigger dynamic Spinner Set layout adjustment once the page is fully active/visible
        if (typeof window.adjustSpinnerSetFontSize === 'function') {
            setTimeout(window.adjustSpinnerSetFontSize, 100);
        }

        // Auto-focus the input field (Desktop only to prevent mobile carousel snap-back)
        setTimeout(() => {
            const input = document.getElementById('word-input');
            const isMobile = window.innerWidth <= 992;
            if (input && !input.disabled && !isMobile) {
                input.focus();
            }

            // Mobile carousel: Ensure board is centered by default and top menu is hidden
            if (window.innerWidth <= 992) {
                if (typeof window.switchPlayPanel === 'function') {
                    window.switchPlayPanel('board', false);
                } else {
                    const playGrid = document.querySelector('.play-grid');
                    if (playGrid) {
                        playGrid.scrollLeft = playGrid.clientWidth;
                    }
                }
                if (typeof window.hideGameRoomTopMenu === 'function') {
                    window.hideGameRoomTopMenu(true);
                }
            }
        }, 100);
    } else if (pageId === 'page-mods') {
        if (typeof window.loadAddedWordsConfig === 'function') {
            window.loadAddedWordsConfig();
        }
        if (typeof window.prefetchTallyDivisions === 'function') {
            window.prefetchTallyDivisions();
        }
    } else if (pageId === 'page-tools') {
        if (typeof window.refreshProfileTool === 'function') {
            window.refreshProfileTool(true); // Force refresh to current user
        }
        if (typeof window.prefetchWordChart === 'function') {
            window.prefetchWordChart();
        }
        // Ensure manual tool state is correct
        if (typeof window.updateManualToolState === 'function') {
            window.updateManualToolState();
        }
    } else if (pageId === 'page-forums') {
        if (!currentUser) {
            navigateToPage('login');
            return;
        }
        if (typeof window.initForum === 'function') {
            window.initForum();
        }
        if (typeof Forum !== 'undefined' && typeof Forum.loadFriends === 'function') {
            Forum.loadFriends();
        }
        if (typeof window.resetForumTab === 'function') {
            window.resetForumTab(true);
        }
        if (typeof Forum !== 'undefined' && typeof Forum.sendHeartbeat === 'function') {
            Forum.sendHeartbeat();
        }
    } else if (pageId === 'page-tournaments') {
        if (typeof window.initTournamentsPage === 'function') {
            window.initTournamentsPage();
        }
    } else if (pageId === 'page-contact') {
        // Default "FROM USER EMAIL" to theirs if they are signed up
        const contactEmailInput = document.getElementById('contact-user-email');
        if (contactEmailInput && currentUserEmail) {
            contactEmailInput.value = currentUserEmail;
        }
    } else if (pageId === 'page-donate') {
        if (typeof window.initDonatePage === 'function') {
            window.initDonatePage();
        }
    }

    if (pageId !== 'page-play') {
        if (window.stopGamePolling) {
            window.stopGamePolling();
        }
    }

    if (pageId !== 'page-lobby') {
        if (typeof window.stopStatsPolling === 'function') {
            window.stopStatsPolling();
        }
    }

    if (pageId !== 'page-tournaments') {
        if (typeof window.stopTournamentPolling === 'function') {
            window.stopTournamentPolling();
        }
    }

    // 3. Handle Lobby Music via Helper
    handleLobbyMusicState();
}

function navigateToPage(pageName) {
    if (window.currentPageId === 'page-login' || document.body.classList.contains('login-active')) {
        return;
    }
    const btn = document.querySelector(`.nav-btn[data-page="${pageName}"]`);
    showPage('page-' + pageName);
    if (btn) updateActiveNav(btn);
}
window.navigateToPage = navigateToPage;

function updateActiveNav(activeBtn) {
window.updateActiveNav = updateActiveNav;
    // Whenever navigation changes, update states
    if (typeof window.updateManualToolState === 'function') {
        window.updateManualToolState();
    }

    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    if (activeBtn && activeBtn.classList) {
        activeBtn.classList.add('active');
    }
}

// Setup authentication listeners (Handled by second definition below)

function switchAuthTab(tab) {
    const verifyForm = document.getElementById('verify-form');
    if (verifyForm) verifyForm.style.display = 'none';
    const tabsContainer = document.querySelector('.auth-tabs');
    if (tabsContainer) tabsContainer.style.display = 'flex';

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    document.querySelectorAll('.auth-form').forEach(form => {
        form.classList.remove('active');
        form.style.display = ''; // restore default display
    });

    if (tab === 'signin') {
        document.querySelector('[data-tab="signin"]').classList.add('active');
        document.getElementById('signin-form').classList.add('active');
    } else {
        document.querySelector('[data-tab="signup"]').classList.add('active');
        document.getElementById('signup-form').classList.add('active');
        populateSignupFlagDropdown();
    }

    // Clear errors & states
    document.getElementById('signin-error').textContent = '';
    document.getElementById('signup-error').textContent = '';
    const uErr = document.getElementById('signup-username-error');
    if (uErr) uErr.textContent = '';
    const eErr = document.getElementById('signup-email-error');
    if (eErr) eErr.textContent = '';
    const fErr = document.getElementById('signup-flag-error');
    if (fErr) fErr.textContent = '';
    
    const signupStatus = document.getElementById('signup-email-status');
    if (signupStatus) signupStatus.textContent = '';
    
    const signupVerifyBox = document.getElementById('signup-verification-box');
    if (signupVerifyBox) signupVerifyBox.style.display = 'none';
    
    const signupSubmitBtn = document.getElementById('signup-submit-btn');
    if (signupSubmitBtn) {
        signupSubmitBtn.disabled = true;
        signupSubmitBtn.style.opacity = '0.6';
    }
    
    const sendEmailBtn = document.getElementById('signup-send-email-btn');
    if (sendEmailBtn) {
        sendEmailBtn.textContent = 'Send Email';
    }
}

async function handleSignIn() {
    const username = document.getElementById('signin-username').value;
    const password = document.getElementById('signin-password').value;
    const captcha = document.getElementById('signin-captcha').value;
    const captcha_id = window._signinCaptchaId || '';
    const errorEl = document.getElementById('signin-error');

    try {
        const response = await fetch('/api/login', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ username, password, captcha, captcha_id })
        });

        const responseText = await response.text();
        let data;
        try {
            data = JSON.parse(responseText);
        } catch (e) {
            console.error('Failed to parse JSON response:', responseText);
            errorEl.textContent = 'Server returned an invalid response. Please try again.';
            if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
            return;
        }

        if (data.success) {
            sessionStorage.removeItem('morpheme_logged_out');
            localStorage.removeItem('morpheme_logged_out');

            localStorage.setItem('morpheme_logged_in', 'true');
            if (data.auth_token) {
                localStorage.setItem('morpheme_auth_token', data.auth_token);
            }
            localStorage.setItem('morpheme_username', data.username);
            currentUser = data.username;
            window.currentUser = currentUser;
            currentUserEmail = data.email;
            window.currentUserEmail = currentUserEmail;
            window.currentUserIsGuest = data.is_guest || false;
            window.currentUserIsMod = Boolean(data.is_mod); // Set here too
            try { localStorage.setItem('morpheme_is_mod', data.is_mod ? 'true' : 'false'); } catch (e) {}
            if (data.user_id) {
                window.currentUserId = data.user_id;
                try { localStorage.setItem('morpheme_user_id', String(data.user_id)); } catch (e) {}
            }
            setCurrentUser(data.username, data.email, false, data.is_mod || false, data.rating);
            if (typeof Forum !== 'undefined' && typeof Forum.loadFriends === 'function') {
                Forum.loadFriends(true);
            }
            
            // Critical: Re-check mod status immediately after successful login
            if (typeof checkModStatus === 'function') {
                checkModStatus();
            }
            if (data.settings) {
                console.log('[settings.js] Settings loaded:', data.settings);
                applySettings(data.settings);
            } else {
                console.log('[settings.js] No settings found, applying defaults');
                applySettings(window.userSettings || {});
            }
            
            window.lastPlayerRating = data.rating;
            navigateToLobby(data.rating);
        } else {
            if (data.banned || data.is_banned) {
                const rText = data.ban_reason || data.reason || 'Violation of community rules';
                if (typeof window.showPermanentBanModal === 'function') {
                    window.showPermanentBanModal(rText);
                }
                errorEl.textContent = `Account permanently banned: ${rText}`;
            } else {
                errorEl.textContent = data.error || data.message || 'Failed to login.';
            }
            if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
        }
    } catch (error) {
        errorEl.textContent = 'An error occurred. Please try again.';
        console.error('Login error:', error);
        if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
    }
}

async function handleSignUp() {
    const username = document.getElementById('signup-username').value.trim();
    const email = document.getElementById('signup-email').value.trim();
    const password = document.getElementById('signup-password').value;
    const confirmPassword = document.getElementById('signup-password-confirm').value;
    const code = document.getElementById('signup-verification-code').value.trim();
    const captcha = document.getElementById('signup-captcha').value.trim();
    const captcha_id = window._signupCaptchaId || '';
    const flag = document.getElementById('signup-flag').value;
    const errorEl = document.getElementById('signup-error');
    const usernameErrorEl = document.getElementById('signup-username-error');
    const emailErrorEl = document.getElementById('signup-email-error');
    const flagErrorEl = document.getElementById('signup-flag-error');

    if (usernameErrorEl) usernameErrorEl.textContent = '';
    if (emailErrorEl) emailErrorEl.textContent = '';
    if (flagErrorEl) flagErrorEl.textContent = '';
    errorEl.textContent = '';

    // Validation
    if (!username) {
        if (usernameErrorEl) usernameErrorEl.textContent = 'Please enter a username';
        else errorEl.textContent = 'Please enter a username';
        return;
    }

    if (username.length < 4 || username.length > 16) {
        if (usernameErrorEl) usernameErrorEl.textContent = 'Username must be 4 to 16 characters';
        else errorEl.textContent = 'Username must be 4 to 16 characters';
        return;
    }

    if (!email) {
        if (emailErrorEl) emailErrorEl.textContent = 'Please enter an email';
        else errorEl.textContent = 'Please enter an email';
        return;
    }

    if (password !== confirmPassword) {
        errorEl.textContent = 'Passwords do not match';
        return;
    }

    if (password.length < 6) {
        errorEl.textContent = 'Password must be at least 6 characters';
        return;
    }

    if (!flag) {
        if (flagErrorEl) flagErrorEl.textContent = 'Please select a flag representing where you live';
        else errorEl.textContent = 'Please select a flag representing where you live';
        return;
    }

    if (!code || code.length !== 6) {
        errorEl.textContent = 'Please request and enter your 6-digit verification code';
        return;
    }

    try {
        const response = await fetch('/api/register', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ username, password, email, captcha, captcha_id, code, flag })
        });

        const responseText = await response.text();
        let data;
        try {
            data = JSON.parse(responseText);
        } catch (e) {
            console.error('Failed to parse JSON response:', responseText);
            errorEl.textContent = 'Server returned an invalid response. Please try again.';
            return;
        }

        if (data.success) {
            localStorage.setItem('morpheme_logged_in', 'true');
            if (data.auth_token) {
                localStorage.setItem('morpheme_auth_token', data.auth_token);
            }
            // Clear any stale logged-out flag and persist the new username so that
            // on re-open the correct account is recognized (not the previously logged-out one)
            sessionStorage.removeItem('morpheme_logged_out');
            localStorage.removeItem('morpheme_logged_out');
            setCurrentUser(data.username, email, false, data.is_mod || false, data.rating);
            window.currentUserIsGuest = false;
            window.lastPlayerRating = data.rating;
            navigateToLobby(data.rating);

        } else {
            if (data.banned || data.is_banned) {
                const rText = data.ban_reason || data.reason || 'Violation of community rules';
                if (typeof window.showPermanentBanModal === 'function') {
                    window.showPermanentBanModal(rText);
                }
                errorEl.textContent = `Registration blocked: ${rText}`;
            } else {
                errorEl.textContent = data.error || data.message || 'Failed to register.';
            }
            if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
        }
    } catch (error) {
        errorEl.textContent = 'An error occurred. Please try again.';
        console.error('Registration error:', error);
        if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
    }
}

async function handleGuestLogin() {
    const captchaInput = document.getElementById('signin-captcha');
    const errorEl = document.getElementById('signin-error');
    const captcha = captchaInput ? captchaInput.value.trim() : '';
    const captcha_id = window._signinCaptchaId || '';
    
    if (!captcha) {
        if (errorEl) errorEl.textContent = 'Please complete the CAPTCHA first to play as a guest.';
        if (captchaInput) {
            try {
                captchaInput.focus({ preventScroll: true });
            } catch (e) {
                captchaInput.focus();
            }
            if (typeof window.scrollCaptchaIntoView === 'function') {
                window.scrollCaptchaIntoView(captchaInput);
            }
        }
        return;
    }

    try {
        const response = await fetch('/api/guest-login', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ captcha, captcha_id })
        });

        const data = await response.json();

        if (data.success) {
            sessionStorage.removeItem('morpheme_logged_out');
            localStorage.removeItem('morpheme_logged_out');

            localStorage.setItem('morpheme_logged_in', 'true');
            if (data.auth_token) {
                localStorage.setItem('morpheme_auth_token', data.auth_token);
            }
            localStorage.setItem('morpheme_username', data.username);
            currentUser = data.username;
            window.currentUser = currentUser;
            window.currentUserIsGuest = true;
            navigateToLobby();
        } else {
            if (errorEl) errorEl.textContent = data.error || data.message || 'Failed to login as guest.';
            if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
        }
    } catch (error) {
        if (errorEl) errorEl.textContent = 'An error occurred. Please try again.';
        console.error('Guest login error:', error);
        if (typeof window.refreshCaptchas === 'function') window.refreshCaptchas();
    }
}

function navigateToLobby(rating = null) {
    if (rating) window.lastPlayerRating = rating;

    // Update UI for logged in state
    updateAuthUI(rating);

    // Show lobby page
    if (typeof window.applyAllSettingsImmediate === 'function') {
        window.applyAllSettingsImmediate();
    }
    showPage('page-lobby');
    const lobbyBtn = document.querySelector('.nav-btn[data-page="lobby"]');
    if (lobbyBtn) {
        updateActiveNav(lobbyBtn);
    }

    // Ensure private matches load instantly
    if (typeof window.loadPrivateMatches === 'function') {
        window.loadPrivateMatches();
    }

    // Load Settings
    if (window.loadSettings) {
        window.loadSettings();
    }

    // New: Re-check moderator status on lobby navigation
    if (typeof checkModStatus === 'function') {
        checkModStatus();
    }
}


function updateAuthUI(rating = null) {
    const loginNavBtn = document.getElementById('nav-login-btn');
    const userDisplay = document.getElementById('user-display');
    const usernameEl = document.getElementById('username-display');

    const isLoggedOut = (sessionStorage.getItem('morpheme_logged_out') === 'true' || localStorage.getItem('morpheme_logged_out') === 'true');
    const activeUser = isLoggedOut ? null : (currentUser || window.currentUser || localStorage.getItem('morpheme_username'));

    if (activeUser) {
        currentUser = activeUser;
        window.currentUser = activeUser;

        if (loginNavBtn) {
            loginNavBtn.classList.add('hidden');
            loginNavBtn.style.display = 'none';
        }
        if (userDisplay) {
            userDisplay.classList.remove('hidden');
            userDisplay.style.display = 'flex';
        }
        if (usernameEl) {
            usernameEl.textContent = activeUser;
            usernameEl.style.color = 'var(--accent-color)';
            // RESTORED: Profile navigation on click
            usernameEl.onclick = () => {
                if (typeof window.performProfileSearch === 'function') {
                    showPage('page-profile');
                    window.performProfileSearch(activeUser);
                }
            };
        }

        // Handle Rating Bar
        renderGameColorBar();
        const activeRating = rating || window.lastPlayerRating || window.currentUserRating;
        if (activeRating) {
            updateUserRatingHighlight(activeRating);
        }

        // Load config-specific ratings
        if (window.loadCurrentUserConfigRatings) {
            window.loadCurrentUserConfigRatings();
        }

        // Handle Mods Button
        const modsBtn = document.getElementById('nav-mods-btn');
        if (modsBtn) {
            const isAuthorized = Boolean(window.currentUserIsMod || (localStorage.getItem('morpheme_is_mod') === 'true'));
            modsBtn.style.display = isAuthorized ? 'block' : 'none';
        }



    } else {
        if (loginNavBtn) {
            loginNavBtn.classList.remove('hidden');
            loginNavBtn.style.display = '';
        }
        if (userDisplay) {
            userDisplay.classList.add('hidden');
            userDisplay.style.display = 'none';
        }
        if (usernameEl) {
            usernameEl.textContent = '';
            usernameEl.onclick = null;
        }
        const modsBtn = document.getElementById('nav-mods-btn');
        if (modsBtn) modsBtn.style.display = 'none';

        // Hide Rating Bar when logged out
        const bar = document.getElementById('game-color-bar');
        if (bar) bar.innerHTML = '';

        // Scroll back to start on logout on mobile devices
        const navEl = document.querySelector('.header .nav') || document.querySelector('.nav');
        if (navEl && window.innerWidth <= 900) {
            navEl.scrollTo({
                left: 0,
                behavior: 'smooth'
            });
        }
    }
}
window.updateAuthUI = updateAuthUI;




async function handleLogout() {
    const logoutBtn = document.getElementById('logout-btn');
    if (logoutBtn) {
        logoutBtn.textContent = 'Logging out...';
        logoutBtn.style.opacity = '0.7';
        logoutBtn.disabled = true;
    }

    const tokenToRevoke = localStorage.getItem('morpheme_auth_token');

    // 1. ALWAYS and UNCONDITIONALLY complete local logout synchronously first
    try {
        console.info('[Auth] Logout initiated (instant local purge)...');

        // Preserve global "read" states (Notices, Forum markers, Lobby Guide Dismissal) across login sessions
        const noticeId = localStorage.getItem('morpheme_read_notice_id');
        const forumViewed = localStorage.getItem('forum_last_viewed');
        const lobbyGuideDismissed = localStorage.getItem('morpheme_lobby_guide_dismissed');

        // Clear session and auth data immediately
        localStorage.clear();
        sessionStorage.clear();
        sessionStorage.setItem('morpheme_logged_out', 'true');
        localStorage.setItem('morpheme_logged_out', 'true');
        
        // Restore non-sensitive global markers
        if (noticeId) localStorage.setItem('morpheme_read_notice_id', noticeId);
        if (forumViewed) localStorage.setItem('forum_last_viewed', forumViewed);
        if (lobbyGuideDismissed) localStorage.setItem('morpheme_lobby_guide_dismissed', lobbyGuideDismissed);
        if (typeof window.initLobbyGuideState === 'function') {
            window.initLobbyGuideState();
        }
        
        // Reset settings state so logged out user's settings/colors never bleed into next user or login screen
        if (typeof window.resetSettingsToDefault === 'function') {
            window.resetSettingsToDefault();
        }
        
        window.currentUserConfigRatings = {};
        window.currentUserIsMod = false;
        window.currentUserIsRootMod = false;
        try { localStorage.removeItem('morpheme_is_mod'); } catch (e) {}
        window.currentUser = null;
        window.currentUserIsGuest = false;
        currentUser = null;

        const modsBtn = document.getElementById('nav-mods-btn');
        if (modsBtn) modsBtn.style.display = 'none';
        document.querySelectorAll('.mod-only-btn').forEach(btn => btn.style.display = 'none');

        // Reset header user display immediately
        const usernameEl = document.getElementById('username-display');
        if (usernameEl) {
            usernameEl.textContent = '';
            usernameEl.onclick = null;
        }
        const userDisplay = document.getElementById('user-display');
        if (userDisplay) {
            userDisplay.classList.add('hidden');
            userDisplay.style.display = 'none';
        }
        const loginNavBtn = document.getElementById('nav-login-btn');
        if (loginNavBtn) {
            loginNavBtn.classList.remove('hidden');
            loginNavBtn.style.display = '';
        }

        // Update auth UI and switch directly to the Login page
        updateAuthUI();
        const gwBtn = document.getElementById('btn-enter-lobby-gateway');
        const loginGwBtn = document.getElementById('btn-login-gateway');
        if (gwBtn) gwBtn.style.display = 'none';
        if (loginGwBtn) {
            loginGwBtn.style.display = '';
            loginGwBtn.textContent = 'LOGIN';
        }

        window.currentPageId = 'page-login';
        showPage('page-login');
        const loginBtn = document.querySelector('.nav-btn[data-page="login"]');
        if (loginBtn) updateActiveNav(loginBtn);
        try {
            history.replaceState(null, null, window.location.pathname + window.location.search);
        } catch(e) {}

        // Refresh user count and captcha on login screen
        if (typeof fetchUserCount === 'function') fetchUserCount();
        if (typeof window.refreshCaptchas === 'function') {
            window.refreshCaptchas();
        }
    } catch (cleanupErr) {
        console.error('[Auth] Error during local logout cleanup:', cleanupErr);
    }

    // 2. Notify server of logout
    try {
        await fetch('/api/logout', {
            method: 'POST',
            credentials: 'include',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ auth_token: tokenToRevoke || null })
        });
    } catch (error) {
        console.warn('[Auth] Error notifying server of logout:', error);
    } finally {
        if (logoutBtn) {
            logoutBtn.textContent = 'Logout';
            logoutBtn.style.opacity = '1';
            logoutBtn.disabled = false;
        }
    }
}



// setupGlobalProfileLogic - Handle global profile triggers (like the rating bar)
function setupGlobalProfileLogic() {
    const bar = document.getElementById('game-color-bar');
    if (bar) {
        bar.addEventListener('click', (e) => {
            const segment = e.target.closest('.color-bar-segment');
            if (segment) {
                const tierName = segment.getAttribute('data-name') || 'Rating Tier';
                const tierLabel = segment.getAttribute('data-label') || '';
                const tierDesc = segment.getAttribute('data-desc') || '';
                const bgColor = segment.style.backgroundColor || '#fff';
                
                const modal = document.getElementById('color-tier-modal');
                if (modal) {
                    document.getElementById('color-tier-title').textContent = tierName;
                    document.getElementById('color-tier-title').style.color = bgColor;
                    document.getElementById('color-tier-icon').style.color = bgColor;
                    document.getElementById('color-tier-range').textContent = `Rating Range: ${tierLabel}`;
                    document.getElementById('color-tier-desc').textContent = tierDesc;
                    const swatch = document.getElementById('color-tier-swatch');
                    if (swatch) {
                        swatch.style.backgroundColor = bgColor;
                        swatch.classList.remove('rating-shine-4000', 'rating-shine-5000', 'rating-shine-6000', 'rating-shine-7000');
                        const shineClass = segment.getAttribute('data-shine') || '';
                        if (shineClass) {
                            swatch.classList.add(shineClass);
                        }
                    }
                    modal.classList.remove('hidden');
                }
            }
        });
    }
}

function setupMobileLogic() {
    // Add any mobile-specific listeners or adjustments
    window.addEventListener('resize', () => {
        const isMobile = window.innerWidth <= 768;
        document.body.classList.toggle('is-mobile', isMobile);
    });
}

function populateSignupFlagDropdown() {
    const select = document.getElementById('signup-flag');
    if (!select) return;
    if (select.children.length > 1) return; // already populated

    const list = window.ALL_FLAGS;
    if (!list) {
        console.warn("ALL_FLAGS is not defined yet.");
        return;
    }

    list.forEach(item => {
        if (item.code === 'ZZ' || item.name.toLowerCase().includes('none')) return;
        const option = document.createElement('option');
        option.value = item.flag;
        option.textContent = `${item.name} ${item.flag}`;
        select.appendChild(option);
    });
}

// Setup authentication
function setupAuth() {
    // CAPTCHA helper logic
    window.refreshCaptchas = function() {
        const generateCaptchaId = () => 'cap_' + Math.random().toString(36).substring(2, 11) + '_' + Date.now();
        
        const signinForm = document.getElementById('signin-form');
        if (signinForm) {
            const signinImg = signinForm.querySelector('.captcha-img');
            const signinId = generateCaptchaId();
            window._signinCaptchaId = signinId;
            if (signinImg) {
                signinImg.src = '/api/captcha?id=' + encodeURIComponent(signinId) + '&t=' + Date.now();
            }
            const signinCaptcha = document.getElementById('signin-captcha');
            if (signinCaptcha) signinCaptcha.value = '';
        }

        const signupForm = document.getElementById('signup-form');
        if (signupForm) {
            const signupImg = signupForm.querySelector('.captcha-img');
            const signupId = generateCaptchaId();
            window._signupCaptchaId = signupId;
            if (signupImg) {
                signupImg.src = '/api/captcha?id=' + encodeURIComponent(signupId) + '&t=' + Date.now();
            }
            const signupInput = document.getElementById('signup-captcha');
            if (signupInput) signupInput.value = '';
        }
    };

    // Attach click handlers to refresh CAPTCHA on image container clicks
    document.querySelectorAll('.captcha-image-box').forEach(box => {
        box.addEventListener('click', () => {
            window.refreshCaptchas();
        });
    });

    // Keep CAPTCHA input + image visible above mobile virtual keyboard on focus/tap
    const isMobileViewport = () => window.innerWidth <= 900 || 'ontouchstart' in window || (window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
    const scrollCaptchaContainerNow = (inputEl) => {
        if (!inputEl) return;
        const container = inputEl.closest('.captcha-container') || inputEl;
        try {
            const rect = container.getBoundingClientRect();
            const vv = window.visualViewport;
            const vvTop = vv ? vv.offsetTop : 0;
            const vvHeight = (typeof window.getEffectiveViewportHeight === 'function')
                ? window.getEffectiveViewportHeight()
                : (vv ? vv.height : window.innerHeight);
            const topBar = document.getElementById('top-menu-bar') || document.querySelector('.header');
            let headerOffset = 14;
            if (topBar && topBar.offsetHeight > 0) {
                const pos = window.getComputedStyle(topBar).position;
                if (pos === 'fixed' || pos === 'sticky') {
                    headerOffset = topBar.offsetHeight + 10;
                }
            }
            // Place CAPTCHA near the top of the visual viewport so both the CAPTCHA
            // image/input and the submit button below remain comfortably above the keyboard.
            let desiredTopInVV = headerOffset + 14;
            if (desiredTopInVV + rect.height + 24 > vvHeight) {
                desiredTopInVV = Math.max(8, vvHeight - rect.height - 24);
            }
            const targetY = window.scrollY + rect.top - vvTop - desiredTopInVV;
            window.scrollTo({
                top: Math.max(0, targetY),
                behavior: 'auto'
            });
        } catch (e) {
            try {
                container.scrollIntoView({ behavior: 'auto', block: 'start' });
            } catch (e2) {}
        }
    };
    window.scrollCaptchaIntoView = function(inputEl) {
        if (!inputEl) return;
        const doScroll = () => scrollCaptchaContainerNow(inputEl);
        requestAnimationFrame(doScroll);
        setTimeout(doScroll, 80);
        setTimeout(doScroll, 200);
        setTimeout(doScroll, 400);
        setTimeout(doScroll, 700);
    };
    ['signin-captcha', 'signup-captcha'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('focus', () => {
                if (isMobileViewport()) {
                    window.scrollCaptchaIntoView(el);
                }
            });
            el.addEventListener('click', () => {
                if (isMobileViewport()) {
                    window.scrollCaptchaIntoView(el);
                }
            });
        }
    });
    if (!window._captchaViewportResizeBound) {
        window._captchaViewportResizeBound = true;
        const onViewportResize = () => {
            if (!isMobileViewport()) return;
            const active = document.activeElement;
            if (active && (active.id === 'signin-captcha' || active.id === 'signup-captcha')) {
                scrollCaptchaContainerNow(active);
            }
        };
        if (window.visualViewport) {
            window.visualViewport.addEventListener('resize', onViewportResize, { passive: true });
        }
        window.addEventListener('resize', onViewportResize, { passive: true });
        window.addEventListener('nativekeyboardchange', onViewportResize, { passive: true });
    }

    // Initial CAPTCHA population
    window.refreshCaptchas();

    // Tab switching
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.getAttribute('data-tab');
            switchAuthTab(tab);
            window.refreshCaptchas(); // Automatically refresh when switching views
        });
    });

    // Logout button
    const logoutBtn = document.getElementById('logout-btn');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', handleLogout);
    }

    // Populate registration flag dropdown dynamically if active
    const isSignupActive = document.getElementById('signup-form') && document.getElementById('signup-form').classList.contains('active');
    if (isSignupActive) {
        populateSignupFlagDropdown();
    }

    // Sign in form
    const signinForm = document.getElementById('signin-form');
    if (signinForm) {
        signinForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            await handleSignIn();
        });
    }

    // Sign up form
    const signupForm = document.getElementById('signup-form');
    if (signupForm) {
        signupForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            await handleSignUp();
        });
    }

    // Guest login button
    const guestBtn = document.getElementById('guest-login-btn');
    if (guestBtn) {
        guestBtn.addEventListener('click', async () => {
            await handleGuestLogin();
        });
    }

    // Signup Send Email button
    const sendEmailBtn = document.getElementById('signup-send-email-btn');
    if (sendEmailBtn) {
        sendEmailBtn.addEventListener('click', async () => {
            const username = document.getElementById('signup-username').value.trim();
            const email = document.getElementById('signup-email').value.trim();
            const errorEl = document.getElementById('signup-error');
            const usernameErrorEl = document.getElementById('signup-username-error');
            const emailErrorEl = document.getElementById('signup-email-error');
            const flagErrorEl = document.getElementById('signup-flag-error');
            const statusEl = document.getElementById('signup-email-status');
            const verificationBox = document.getElementById('signup-verification-box');
            const signupSubmitBtn = document.getElementById('signup-submit-btn');

            if (usernameErrorEl) usernameErrorEl.textContent = '';
            if (emailErrorEl) emailErrorEl.textContent = '';
            if (flagErrorEl) flagErrorEl.textContent = '';
            errorEl.textContent = '';
            statusEl.textContent = '';
            statusEl.style.color = '#c5c6c7';

            if (!username) {
                if (usernameErrorEl) usernameErrorEl.textContent = 'Please enter a username first';
                else errorEl.textContent = 'Please enter a username first';
                return;
            }
            if (username.length < 4 || username.length > 16) {
                if (usernameErrorEl) usernameErrorEl.textContent = 'Username must be 4 to 16 characters';
                else errorEl.textContent = 'Username must be 4 to 16 characters';
                return;
            }
            if (!email) {
                if (emailErrorEl) emailErrorEl.textContent = 'Please enter an email first';
                else errorEl.textContent = 'Please enter an email first';
                return;
            }
            const flag = document.getElementById('signup-flag').value;
            if (!flag) {
                if (flagErrorEl) flagErrorEl.textContent = 'Please select a flag representing where you live first';
                else errorEl.textContent = 'Please select a flag representing where you live first';
                return;
            }

            sendEmailBtn.disabled = true;
            sendEmailBtn.textContent = 'Sending...';

            try {
                const response = await fetch('/api/send-signup-verification', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ username, email, flag })
                });

                const data = await response.json();

                if (data.success) {
                    statusEl.textContent = 'Verification code sent to your email! Please check your Junk mail in 1 or 2 minutes if you do not see it.';
                    statusEl.style.color = '#00ff66';
                    
                    // Reveal the 6-digit box
                    if (verificationBox) {
                        verificationBox.style.display = 'flex';
                    }
                    
                    // Enable the main signup submit button
                    if (signupSubmitBtn) {
                        signupSubmitBtn.disabled = false;
                        signupSubmitBtn.style.opacity = '1';
                    }

                    // Change button to Resend Email
                    sendEmailBtn.textContent = 'Resend Email';
                    
                    // Focus on the code input
                    const codeInput = document.getElementById('signup-verification-code');
                    if (codeInput) {
                        codeInput.value = '';
                        codeInput.focus();
                    }
                } else {
                    const errMsg = data.error || 'Failed to send verification code.';
                    const lower = errMsg.toLowerCase();
                    if (lower.includes('username') && usernameErrorEl) {
                        usernameErrorEl.textContent = errMsg;
                    } else if (lower.includes('email') && emailErrorEl) {
                        emailErrorEl.textContent = errMsg;
                    } else if (lower.includes('flag') && flagErrorEl) {
                        flagErrorEl.textContent = errMsg;
                    } else {
                        errorEl.textContent = errMsg;
                    }
                    sendEmailBtn.textContent = 'Send Email';
                }
            } catch (err) {
                errorEl.textContent = 'An error occurred. Please try again.';
                console.error(err);
                sendEmailBtn.textContent = 'Send Email';
            } finally {
                sendEmailBtn.disabled = false;
            }
        });
    }

    // Filter registration username to only allow letters, numbers, and underscores
    const signupUsernameInput = document.getElementById('signup-username');
    if (signupUsernameInput) {
        const filterUsername = () => {
            const orig = signupUsernameInput.value;
            const clean = orig.replace(/[^a-zA-Z0-9_]/g, '').slice(0, 16);
            if (orig !== clean) {
                const cursor = signupUsernameInput.selectionStart;
                signupUsernameInput.value = clean;
                if (cursor != null) {
                    const diff = orig.length - clean.length;
                    const newPos = Math.max(0, cursor - diff);
                    signupUsernameInput.setSelectionRange(newPos, newPos);
                }
            }
        };
        signupUsernameInput.addEventListener('input', () => {
            filterUsername();
            const el = document.getElementById('signup-username-error');
            if (el) el.textContent = '';
        });
        signupUsernameInput.addEventListener('paste', () => {
            setTimeout(filterUsername, 0);
        });
    }
    const signupEmailInput = document.getElementById('signup-email');
    if (signupEmailInput) {
        signupEmailInput.addEventListener('input', () => {
            const el = document.getElementById('signup-email-error');
            if (el) el.textContent = '';
        });
    }
    const signupFlagSelect = document.getElementById('signup-flag');
    if (signupFlagSelect) {
        signupFlagSelect.addEventListener('change', () => {
            const el = document.getElementById('signup-flag-error');
            if (el) el.textContent = '';
        });
    }
}

function updateActiveRoomsPanel(gameType, time, dimensions) {
    const infoDiv = document.getElementById('selected-game-info');
    const roomsList = document.getElementById('rooms-list');

    if (infoDiv) {
        infoDiv.innerHTML = `
            <span class="selected-game-type"><strong>${gameType}</strong></span>
            <span class="selected-game-sep"> &bull; </span>
            <span class="selected-game-params">Board: <strong>${dimensions}</strong> | Time: <strong>${time}</strong></span>
        `;
    }

    if (roomsList) {
        roomsList.innerHTML = `
            <p style="color: var(--text-secondary); text-align: center; padding: 2rem;">
                No active rooms found. Create a new room to get started!
            </p>
        `;
    }
}

function selectRoom(roomName) {
    selectedRoom = roomName;
    const playBtn = document.getElementById('play-btn');
    if (playBtn) playBtn.disabled = false;
}

// Define standardized rating ranges globaly for reuse


// Helper to get color for any rating
window.getRatingColor = function (rating) {
    if (rating === undefined || rating === null || rating === 0 || rating === 'Unrated' || rating === 'unrated') return '#ffffff';
    // Find matching range
    const match = RATING_RANGES.find(r => rating >= r.min && rating <= r.max);
    if (match) return match.color;

    // Fallback logic if out of bounds
    if (rating < 1) return RATING_RANGES[0].color;
    return '#a020f0'; // Super high (Purple)
};

// Helper to get progressive shine class for the top 4 rating ranges
window.getRatingShineClass = function (rating) {
    if (rating === undefined || rating === null || rating === 'Unrated' || rating === 'unrated') return '';
    const r = parseFloat(rating);
    if (isNaN(r)) return '';
    if (r >= 7000) return 'rating-shine-7000';
    if (r >= 6000) return 'rating-shine-6000';
    if (r >= 5000) return 'rating-shine-5000';
    if (r >= 4000) return 'rating-shine-4000';
    return '';
};

window.renderRatingSquareHtml = function (rating, extraClass = '', isGuest = false) {
    const isUnrated = isGuest || rating === undefined || rating === null || rating === 'Unrated' || rating === 'unrated' || Number(rating) <= 0 || Number.isNaN(Number(rating));
    const r = isUnrated ? 0 : Math.round(Number(rating));
    const color = isUnrated ? '#ffffff' : (window.getRatingColor ? window.getRatingColor(r) : '#ffffff');
    const shineClass = (!isUnrated && window.getRatingShineClass) ? window.getRatingShineClass(r) : '';
    const cls = ['rating-square', 'inline-rating-square', extraClass, shineClass].filter(Boolean).join(' ');
    return `<span class="${cls}" style="background-color: ${color};"></span>`;
};

window.showAlertModal = function (title, message, priority = false) {
    const modal = document.getElementById('generic-info-modal');
    const titleEl = document.getElementById('generic-modal-title');
    const bodyEl = document.getElementById('generic-modal-body');
    const okBtn = document.getElementById('generic-modal-ok-btn');
    const closeBtn = document.getElementById('close-generic-modal');
    
    // If a priority modal is already showing (e.g. Inactivity Kick), 
    // don't let a normal notice (e.g. Lobby Notice) overwrite it immediately.
    if (window._hasPriorityModal && !priority) {
        console.log('[Modal] Normal modal suppressed by priority modal.');
        return;
    }

    if (modal && titleEl && bodyEl) {
        if (priority) window._hasPriorityModal = true;
        titleEl.textContent = title || 'Notice';
        bodyEl.innerHTML = `<div style="text-align: center; font-size: 1.05rem; line-height: 1.6; color: var(--text-primary, #ffffff);">${message}</div>`;
        modal.classList.remove('hidden');
        modal.style.display = 'flex';
        modal.style.zIndex = '100001';
        
        const closeModal = (e) => {
            if (e) {
                try { e.preventDefault(); e.stopPropagation(); } catch(err) {}
            }
            modal.classList.add('hidden');
            modal.style.display = 'none';
            window._hasPriorityModal = false;
        };

        if (okBtn) okBtn.onclick = closeModal;
        if (closeBtn) closeBtn.onclick = closeModal;
        modal.onclick = (e) => {
            if (e.target === modal) closeModal(e);
        };
    } else if (window._nativeAlert) {
        window._nativeAlert(message);
    } else {
        alert(message);
    }
};

let _timeoutCountdownInterval = null;

// Global showTimeoutBanModal definition with live real-time dynamic countdown
window.showTimeoutBanModal = function(toData) {
    const data = toData || window._userTimeoutInfo || {};
    const rText = data.reason || data.timeout_reason || 'Moderator timeout';
    const serverRemSec = typeof data.remaining_seconds === 'number' ? data.remaining_seconds : 0;
    const fetchTime = Date.now();

    function getLiveRemainingText() {
        if (!serverRemSec || serverRemSec <= 0) {
            return data.remaining || 'a temporary timeout';
        }
        const elapsedSec = Math.floor((Date.now() - fetchTime) / 1000);
        const currentRemSec = Math.max(0, serverRemSec - elapsedSec);
        if (currentRemSec <= 0) {
            return 'Expired (Lifting...)';
        }
        const totalMins = Math.ceil(currentRemSec / 60);
        if (totalMins >= 60) {
            const h = Math.floor(totalMins / 60);
            const m = totalMins % 60;
            const hStr = h === 1 ? '1 hour' : `${h} hours`;
            if (m === 0) return hStr;
            const mStr = m === 1 ? '1 minute' : `${m} minutes`;
            return `${hStr} ${mStr}`;
        }
        return totalMins === 1 ? '1 minute' : `${totalMins} minutes`;
    }

    const dText = getLiveRemainingText();
    const msg = `You are currently placed on a temporary timeout from all game rooms.<br><br><strong>Reason:</strong> <span style="color: var(--text-primary); font-weight: 600;">${rText}</span><br><br><strong>Time Remaining:</strong> <span id="active-timeout-countdown-display" style="color: #f59e0b; font-size: 1.15rem; font-weight: 700;">${dText}</span><br><br>To keep matches fair and respectful for all players, room access is temporarily restricted during a timeout period.<br><br>Please wait until your timeout expires before joining another match!`;
    
    if (typeof window.showAlertModal === 'function') {
        window.showAlertModal('Account Timed Out', msg, true);
    } else {
        alert(`Account Timed Out\n\nReason: ${rText}\nTime Remaining: ${dText}`);
    }

    if (_timeoutCountdownInterval) {
        clearInterval(_timeoutCountdownInterval);
        _timeoutCountdownInterval = null;
    }

    _timeoutCountdownInterval = setInterval(async () => {
        const countDisplay = document.getElementById('active-timeout-countdown-display');
        const liveText = getLiveRemainingText();
        if (countDisplay) {
            countDisplay.textContent = liveText;
        }
        if (liveText.startsWith('Expired')) {
            clearInterval(_timeoutCountdownInterval);
            _timeoutCountdownInterval = null;
            if (typeof window.syncLobbyTimeoutState === 'function') {
                await window.syncLobbyTimeoutState();
            }
        }
    }, 1000);
};

// Global showPermanentBanModal definition for banned users
window.showPermanentBanModal = function(banReason) {
    const rText = banReason || 'Violation of community terms';
    const msg = `Your account and associated IP address have been permanently banned from Morpheme.<br><br><strong>Reason:</strong> <span style="color: #f43f5e; font-size: 1.05rem; font-weight: 700;">${rText}</span><br><br>Permanent bans are issued for severe violations of platform rules (such as cheating, botting, or abusive behavior). All account stats and data have been terminated.`;
    
    if (typeof window.showAlertModal === 'function') {
        window.showAlertModal('Account Permanently Banned', msg, true);
    } else {
        alert(`Account Permanently Banned\n\nReason: ${rText}`);
    }
};

window.lockAllGameRoomsUI = function(timeoutData) {
    const isBanned = Boolean(timeoutData && (timeoutData.banned || timeoutData.is_banned));
    if (isBanned) {
        window._userIsBanned = true;
    }
    window._userIsTimedOut = true;
    window._userTimeoutInfo = timeoutData || { timed_out: true };
    
    const reason = (timeoutData && (timeoutData.ban_reason || timeoutData.timeout_reason || timeoutData.reason)) || 'Violation of community rules';
    const durStr = isBanned ? ' (Permanent Ban)' : ((timeoutData && (timeoutData.remaining || timeoutData.duration_str)) ? ` (${timeoutData.remaining || timeoutData.duration_str} remaining)` : '');
    const tooltip = isBanned ? `Account Permanently Banned: ${reason} (Click for details)` : `Account Timed Out: Game rooms locked${durStr} (Click for details)`;

    // Target all room cards, buttons, inputs, and play navigation
    const targets = document.querySelectorAll(
        '.game-btn, .acc-btn, .fcfs-btn, .split-btn, .confirm-create-room-btn, #create-room-btn, .join-room-btn, .spectate-btn, .nav-btn[data-page="play"], .room-card, .room-item, #dynamic-rooms-container button, .rating-input, #play-btn, #quick-play-btn'
    );
    targets.forEach(el => {
        el.classList.add('timeout-locked');
        // Do NOT set HTML disabled attribute, which suppresses mouse click events in browsers.
        // Instead, keeping pointer-events: auto ensures user clicks fire and open the popup modal explaining why.
        el.removeAttribute('disabled');
        el.style.pointerEvents = 'auto';
        el.style.cursor = 'not-allowed';
        el.title = tooltip;
    });

    // Also attach a prominent warning banner inside #dynamic-rooms-container or #rooms-list or .main-lobby
    const container = document.getElementById('dynamic-rooms-container') || document.getElementById('rooms-list') || document.querySelector('.main-lobby') || document.querySelector('.lobby-header');
    if (container && !document.getElementById('timeout-lobby-banner')) {
        const banner = document.createElement('div');
        banner.id = 'timeout-lobby-banner';
        banner.className = 'timeout-lobby-banner';
        banner.style.cssText = 'background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; border-radius: 8px; padding: 12px 16px; margin: 8px 0 12px 0; text-align: center; color: #fca5a5; font-size: 0.95rem; font-weight: 600; display: flex; align-items: center; justify-content: center; gap: 8px; box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2); cursor: pointer;';
        if (isBanned) {
            banner.innerHTML = `<i class="fa fa-ban" style="color: #ef4444; font-size: 1.1rem;"></i> Account Permanently Banned: ${reason} <span style="text-decoration: underline; font-size: 0.85rem; margin-left: 6px;">(Click for details)</span>`;
        } else {
            banner.innerHTML = `<i class="fa fa-ban" style="color: #ef4444; font-size: 1.1rem;"></i> Account Restricted: Game rooms are locked while on active timeout${durStr}. <span style="text-decoration: underline; font-size: 0.85rem; margin-left: 6px;">(Click for details)</span>`;
        }
        banner.onclick = () => {
            if (isBanned) {
                if (typeof window.showPermanentBanModal === 'function') window.showPermanentBanModal(reason);
                else if (typeof window.showAlertModal === 'function') window.showAlertModal('Account Permanently Banned', `Your account has been permanently banned.<br><br><strong>Reason:</strong> ${reason}`, true);
            } else if (typeof window.showTimeoutBanModal === 'function') {
                window.showTimeoutBanModal(window._userTimeoutInfo);
            }
        };
        container.prepend(banner);
    }
};

window.clearTimeoutLockUI = function() {
    window._userIsTimedOut = false;
    window._userIsBanned = false;
    window._userTimeoutInfo = null;
    const targets = document.querySelectorAll(
        '.game-btn, .acc-btn, .fcfs-btn, .split-btn, .confirm-create-room-btn, #create-room-btn, .join-room-btn, .spectate-btn, .nav-btn[data-page="play"], .room-card, .room-item, #dynamic-rooms-container button, .rating-input, #play-btn, #quick-play-btn'
    );
    targets.forEach(el => {
        el.classList.remove('timeout-locked');
        el.removeAttribute('disabled');
        el.style.pointerEvents = '';
        el.style.cursor = '';
        if (el.title && (el.title.startsWith("Account Timed Out") || el.title.startsWith("Account Permanently Banned") || el.title.startsWith("Account Locked"))) {
            el.title = "";
        }
    });
    const banner = document.getElementById('timeout-lobby-banner');
    if (banner) banner.remove();
};

window.handleImmediateTimeout = function(timeoutData) {
    if (!timeoutData) return;
    window.lockAllGameRoomsUI(timeoutData);
    
    // If user is currently in a room, immediately eject to lobby
    if (window.currentPageId === 'page-play' || window.currentRoomId) {
        if (typeof window.ejectToLobby === 'function') {
            const dur = timeoutData.remaining || timeoutData.duration_str || '10 minutes';
            const r = timeoutData.ban_reason || timeoutData.timeout_reason || timeoutData.reason || timeoutData.error || 'Community rules violation';
            window.ejectToLobby(`timeout:${dur}|${r}`);
        } else if (typeof window.showPage === 'function') {
            window.showPage('page-lobby');
        }
    }
    
    if (timeoutData.banned || timeoutData.is_banned) {
        const rText = timeoutData.ban_reason || timeoutData.reason || 'Violation of community rules';
        if (typeof window.showPermanentBanModal === 'function') {
            window.showPermanentBanModal(rText);
        } else if (typeof window.showAlertModal === 'function') {
            window.showAlertModal('Account Permanently Banned', `Your account has been permanently banned.<br><br><strong>Reason:</strong> ${rText}`, true);
        }
    } else if (typeof window.showTimeoutBanModal === 'function') {
        window.showTimeoutBanModal(timeoutData);
    }
};

window.checkAccountTimeoutAndAlert = async function() {
    try {
        const toResp = await fetch('/api/user/my_timeout_status?_t=' + Date.now(), { cache: 'no-store' });
        const toData = await toResp.json();
        
        if (toData && (toData.banned || toData.is_banned)) {
            window._userIsBanned = true;
            window._userIsTimedOut = true;
            window._userTimeoutInfo = toData;
            window.lockAllGameRoomsUI(toData);
            const rText = toData.ban_reason || toData.reason || 'Violation of community rules';
            if (typeof window.showPermanentBanModal === 'function') {
                window.showPermanentBanModal(rText);
            } else if (typeof window.showAlertModal === 'function') {
                window.showAlertModal('Account Permanently Banned', `Your account has been permanently banned.<br><br><strong>Reason:</strong> ${rText}`, true);
            }
            return true;
        }

        const isTimedOut = !!(toData && toData.timed_out);
        if (isTimedOut) {
            window.lockAllGameRoomsUI(toData);
            if (typeof window.showTimeoutBanModal === 'function') {
                window.showTimeoutBanModal(toData);
            }
            return true;
        } else if (window._userIsTimedOut || window._userIsBanned) {
            window.clearTimeoutLockUI();
        }
    } catch(e) {}
    return false;
};

// Capture-phase global click interceptor for all game entry buttons while on active timeout or ban
document.addEventListener('click', async (e) => {
    const rawTarget = e.target;
    if (!rawTarget) return;
    const target = rawTarget.nodeType === 3 ? rawTarget.parentElement : rawTarget;
    if (!target || typeof target.closest !== 'function') return;

    const lockedBtn = target.closest(
        '.game-btn, .acc-btn, .fcfs-btn, .split-btn, .confirm-create-room-btn, #create-room-btn, .join-room-btn, .spectate-btn, .nav-btn[data-page="play"], #play-btn, #quick-play-btn, .room-card, .room-item, .timeout-locked'
    );
    if (!lockedBtn) return;

    const isBanned = Boolean(window._userIsBanned || (window._userTimeoutInfo && (window._userTimeoutInfo.banned || window._userTimeoutInfo.is_banned)));
    const isTimedOut = Boolean(window._userIsTimedOut || (window._userTimeoutInfo && window._userTimeoutInfo.timed_out));

    if (isBanned || isTimedOut) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();
        
        if (isBanned) {
            const rText = (window._userTimeoutInfo && (window._userTimeoutInfo.ban_reason || window._userTimeoutInfo.reason)) || 'Violation of community rules';
            if (typeof window.showPermanentBanModal === 'function') {
                window.showPermanentBanModal(rText);
            } else if (typeof window.showAlertModal === 'function') {
                window.showAlertModal('Account Permanently Banned', `Your account has been permanently banned.<br><br><strong>Reason:</strong> ${rText}`, true);
            } else {
                alert(`Account Permanently Banned\n\nReason: ${rText}`);
            }
            return false;
        }

        // Show timeout modal immediately explaining why and time remaining
        if (typeof window.showTimeoutBanModal === 'function') {
            window.showTimeoutBanModal(window._userTimeoutInfo);
        }

        // Re-verify with server in background so expiration is recognized instantaneously
        const isStillTimedOut = await window.checkAccountTimeoutAndAlert();
        if (!isStillTimedOut) {
            // Timeout expired! Simulate click to trigger original button action smoothly
            setTimeout(() => {
                lockedBtn.click();
            }, 50);
        }
        return false;
    }
}, true);

// Global intercept for native alerts so all popup messages use the styled modal layout
if (!window._nativeAlert) {
    window._nativeAlert = window.alert;
}
window.alert = function (message) {
    if (typeof window.showAlertModal === 'function') {
        window.showAlertModal('Notice', message);
    } else if (window._nativeAlert) {
        window._nativeAlert(message);
    }
};

window.showConfirmModal = function (title, message, onConfirm, okText = 'Confirm', cancelText = 'Cancel') {
    const modal = document.getElementById('generic-confirm-modal');
    const titleEl = document.getElementById('generic-confirm-title');
    const bodyEl = document.getElementById('generic-confirm-body');
    const cancelBtn = document.getElementById('generic-confirm-cancel');
    const okBtn = document.getElementById('generic-confirm-ok');

    if (modal && titleEl && bodyEl && cancelBtn && okBtn) {
        titleEl.textContent = title;
        bodyEl.innerHTML = `<p style="white-space: pre-wrap; margin: 0; line-height: 1.5;">${message}</p>`;
        okBtn.textContent = okText;
        cancelBtn.textContent = cancelText;

        if (okText && okText.toLowerCase().includes('ban')) {
            okBtn.style.background = '#e11d48';
            okBtn.style.borderColor = '#be123c';
            okBtn.style.color = '#ffffff';
        } else if (okText && okText.toLowerCase().includes('timeout')) {
            okBtn.style.background = '#d97706';
            okBtn.style.borderColor = '#b45309';
            okBtn.style.color = '#ffffff';
        } else {
            okBtn.style.background = '';
            okBtn.style.borderColor = '';
            okBtn.style.color = '';
        }

        const cleanup = () => {
            modal.style.display = 'none';
            modal.classList.add('hidden');
            okBtn.textContent = 'Confirm';
            cancelBtn.textContent = 'Cancel';
            okBtn.style.background = '';
            okBtn.style.borderColor = '';
            okBtn.style.color = '';
            cancelBtn.onclick = null;
            okBtn.onclick = null;
            modal.onclick = null;
        };

        cancelBtn.onclick = () => { cleanup(); };
        const closeBtn = document.getElementById('close-generic-confirm');
        if (closeBtn) closeBtn.onclick = () => { cleanup(); };
        modal.onclick = (e) => {
            if (e.target === modal) cleanup();
        };

        okBtn.onclick = () => {
            cleanup();
            if (onConfirm) onConfirm();
        };

        modal.classList.remove('hidden');
        modal.style.display = 'flex';
        modal.style.setProperty('z-index', '100020', 'important');
    } else {
        // Fallback to native confirm if modal isn't injected yet
        if (confirm(message)) {
            if (onConfirm) onConfirm();
        }
    }
};

function renderGameColorBar() {
    const isTournament = Boolean(window.isTournamentPlay || (typeof isTournamentPlay !== 'undefined' && isTournamentPlay) || localStorage.getItem('tournament_play_active') || document.body.classList.contains('is-tournament-round'));
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    const bar = document.getElementById('game-color-bar');
    if (!bar) return;
    if (isTournament || isSubanagrams) {
        bar.style.setProperty('display', 'none', 'important');
        return;
    }
    
    // Optimization: Build entire HTML string first to avoid DOM thrashing
    let html = '';
    RATING_RANGES.forEach(range => {
        const rangeText = `${range.min}-${range.max === 99999 ? '∞' : range.max}`;
        const escapedDesc = (range.desc || '').replace(/"/g, '&quot;');
        const shineClass = window.getRatingShineClass ? window.getRatingShineClass(range.min) : '';
        const shineOverlay = shineClass ? '<span class="color-bar-shine"></span>' : '';
        html += `<div class="color-bar-segment${shineClass ? ` ${shineClass}` : ''}" 
                      style="background-color: ${range.color};" 
                      data-name="${range.name.toUpperCase()}" 
                      data-label="${rangeText}"
                      data-desc="${escapedDesc}"
                      data-shine="${shineClass}"
                      data-min="${range.min}"
                      title="${range.name.toUpperCase()} (${rangeText})">
                      ${shineOverlay}
                 </div>`;
    });

    
    if (bar.innerHTML !== html) {
        bar.innerHTML = html;
    }
}

/**
 * Highlights the segment in the color bar that matches current uniqueness/difficulty
 */
/**
 * Highlights the segment in the color bar that matches current board difficulty
 */
function updateColorBarHighlight(difficulty, uniqueness) {
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) return;
    const bar = document.getElementById('game-color-bar');
    if (!bar) return;

    const segments = bar.querySelectorAll('.color-bar-segment');
    segments.forEach(s => s.classList.remove('active'));

    let targetIndex = 0;
    const pct = Math.round(uniqueness * 100);
    
    // TIER MAPPING FOR SPINNER HIGHLIGHT (13 segments total)
    if (pct < 40) {
        targetIndex = Math.floor((pct / 40) * 5);
    } else if (pct < 70) {
        targetIndex = 5 + Math.floor(((pct - 40) / 30) * 7);
    } else {
        targetIndex = 12;
    }
    
    targetIndex = Math.min(Math.max(targetIndex, 0), 12);
    
    if (segments[targetIndex]) {
        segments[targetIndex].classList.add('active');
    }
}

/**
 * Specifically highlights the segment for the USER'S CURRENT RATING with the pulsing effect.
 */
window.updateUserRatingHighlight = function(rating) {
    const isSubanagrams = (window.lastGameState && window.lastGameState.game_type === 'subanagrams') || document.body.classList.contains('is-subanagrams');
    if (isSubanagrams) return;
    const bar = document.getElementById('game-color-bar');
    if (!bar) return;

    const segments = bar.querySelectorAll('.color-bar-segment');
    segments.forEach(s => {
        s.classList.remove('user-rating-segment');
        s.classList.remove('flash-white');
        s.classList.remove('user-rating-segment-white');
    });

    const numRating = Number(rating);
    if (isNaN(numRating) || numRating <= 0) return;

    // Find the range index that matches the user's rating
    const rangeIndex = RATING_RANGES.findIndex(r => numRating >= r.min && numRating <= r.max);
    
    if (rangeIndex !== -1 && segments[rangeIndex]) {
        segments[rangeIndex].classList.add('user-rating-segment');
        // When rating is high (2000+), flash white so the user can clearly see where they stand
        if (numRating >= 2000) {
            segments[rangeIndex].classList.add('flash-white');
            segments[rangeIndex].classList.add('user-rating-segment-white');
        }
    }
}

// Presence Beacon: Notify server when browser tab is closed on desktop
// NOTE: Mobile browsers (Safari/Chrome) fire pagehide on minimize/app switch.
// Never send presence leave on mobile or while in a game room to prevent false eviction!
window.addEventListener('pagehide', (e) => {
    const isMobile = (window.innerWidth <= 992) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (isMobile || window.currentRoomId || (typeof isOnPlayPage === 'function' && isOnPlayPage())) {
        return;
    }
    if (window.currentUser) {
        navigator.sendBeacon('/api/presence/leave');
    }
});

// === Mobile Viewport & Fullscreen Banner Recovery Engine ===
// Fixes the "half window / split screen frozen midway" bug on iOS/Android PWA and mobile browsers.
// When minimizing/returning to Morpheme or when the Android/iOS system banner
// ("To exit full screen, drag from the top...") appears/disappears, the viewport dimensions
// shift and can leave horizontal panels misaligned.
// This engine safely aligns panels when the app resumes, without interfering with active swipe gestures.

let _isUserTouching = false;
window.addEventListener('touchstart', () => { _isUserTouching = true; }, { passive: true, capture: true });
window.addEventListener('touchend', () => { setTimeout(() => { _isUserTouching = false; }, 300); }, { passive: true, capture: true });
window.addEventListener('touchcancel', () => { setTimeout(() => { _isUserTouching = false; }, 300); }, { passive: true, capture: true });

function _isKeyboardOpen() {
    const el = document.activeElement;
    return !!(el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT'));
}

let _lastVh = 0;
function _updateVhVariable() {
    // Skip updating --vh if the soft keyboard is open, preventing DOM-wide style invalidation & blackouts
    if (_isKeyboardOpen()) return;
    const currentVh = window.innerHeight * 0.01;
    if (Math.abs(currentVh - _lastVh) > 0.5) {
        _lastVh = currentVh;
        document.documentElement.style.setProperty('--vh', currentVh + 'px');
    }
}

function _restoreAllMobilePanels() {
    const pLoad = document.getElementById('page-loading');
    if (pLoad && pLoad.classList.contains('active') && !window._gatewayPassed) return;

    // If the user is currently touching, swiping, or typing in an input, never override scroll or styles!
    if (_isUserTouching || _isKeyboardOpen()) return;

    const isMobile = window.innerWidth <= 900 || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    if (!isMobile) return;
    
    _updateVhVariable();

    // 1. Play Page (.play-grid)
    const playGrid = document.querySelector('.play-grid');
    if (playGrid && typeof window._restorePlayPanel === 'function') {
        window._restorePlayPanel();
    }

    // 2. Tools / Settings / Mods (.tools-split-layout)
    const activePage = document.querySelector('.page.active');
    if (activePage) {
        const layoutEl = activePage.querySelector('.tools-split-layout');
        if (layoutEl) {
            const activePane = layoutEl.querySelector('.tools-content .tool-pane.active, .mod-details.active');
            const targetLeft = activePane ? (layoutEl.clientWidth || layoutEl.scrollWidth) : 0;
            if (Math.abs(layoutEl.scrollLeft - targetLeft) > 2) {
                layoutEl.scrollLeft = targetLeft;
            }
        }
    }

    // 3. Forum Page (.forum-container)
    const forumContainer = document.querySelector('.forum-container');
    if (forumContainer) {
        const activeThread = document.querySelector('.thread-view:not(.hidden), .create-thread-view:not(.hidden)');
        if (activeThread) {
            const mainContent = forumContainer.querySelector('.forum-main');
            if (mainContent) forumContainer.scrollLeft = mainContent.offsetLeft;
        }
    }

    // 4. Lobby Page (.lobby-grid)
    const lobbyGrid = document.querySelector('.lobby-grid');
    if (lobbyGrid && typeof window._restoreLobbyPanel === 'function') {
        window._restoreLobbyPanel();
    }
}

let _viewportRecoveryTimers = [];
window.scheduleMobileViewportRecovery = function() {
    const pLoad = document.getElementById('page-loading');
    if (pLoad && pLoad.classList.contains('active') && !window._gatewayPassed) return;
    if (_isKeyboardOpen()) return;
    _viewportRecoveryTimers.forEach(clearTimeout);
    _viewportRecoveryTimers = [];

    _restoreAllMobilePanels();
    _viewportRecoveryTimers.push(setTimeout(_restoreAllMobilePanels, 100));
    _viewportRecoveryTimers.push(setTimeout(_restoreAllMobilePanels, 350));
};

// Initialize immediately and bind across system lifecycle events
_updateVhVariable();
let _lastRecoveryW = window.innerWidth;
let _lastRecoveryH = window.innerHeight;
window.addEventListener('resize', () => {
    if (_isKeyboardOpen()) return;
    _updateVhVariable();
    const wChanged = Math.abs(window.innerWidth - _lastRecoveryW) > 2;
    const hJump = Math.abs(window.innerHeight - _lastRecoveryH) > 100;
    if (!_isUserTouching && (wChanged || hJump)) {
        _lastRecoveryW = window.innerWidth;
        _lastRecoveryH = window.innerHeight;
        scheduleMobileViewportRecovery();
    }
}, { passive: true });
window.addEventListener('orientationchange', () => {
    _updateVhVariable();
    scheduleMobileViewportRecovery();
}, { passive: true });
window.addEventListener('pageshow', scheduleMobileViewportRecovery, { passive: true });
document.addEventListener('fullscreenchange', scheduleMobileViewportRecovery, { passive: true });
document.addEventListener('webkitfullscreenchange', scheduleMobileViewportRecovery, { passive: true });

document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
        scheduleMobileViewportRecovery();
    }
});

// Mobile Fullscreen Manager: requests fullscreen synchronously upon entering the app (gateway), preserving uninterrupted navigation without repeated OS notices
(function _setupMobileFullscreenManager() {
    function isMobileDevice() {
        return (window.innerWidth <= 900) || /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
    }

    function exitFullscreenForKeyboard() {
        // No-op: Fullscreen is strictly maintained to prevent Android status bar / black strip from appearing
    }

    let initialFullscreenRequested = false;
    let needsResumeFullscreen = false;

    function attemptFullscreen(force) {
        if (!isMobileDevice()) return;

        // Inside the native Flutter WebView app, Android is already in SystemUiMode.immersiveSticky.
        // Calling DOM requestFullscreen() triggers WebChromeClient.onShowCustomView(), causing a white flash & distortion.
        if (window.MorphemeAudioBridge || window.MorphemeFilePicker) {
            if (window.MorphemeAudioBridge && window.MorphemeAudioBridge.postMessage) {
                try {
                    window.MorphemeAudioBridge.postMessage(JSON.stringify({ action: 'hideSystemBars' }));
                } catch (e) {}
            }
            return;
        }
        
        // Return early if already in fullscreen
        if (document.fullscreenElement || document.webkitFullscreenElement) return;

        // Only allow fullscreen when explicitly forced (user tapped gateway button to enter app, or returning from minimize)
        if (!force && initialFullscreenRequested) return;

        // On gateway screen, only allow fullscreen if explicitly forced (user tapped gateway button)
        const pLoad = document.getElementById('page-loading');
        if (!force && pLoad && pLoad.classList.contains('active') && !window._gatewayPassed && !window._gatewayTransitioning) {
            return;
        }

        const fullListModal = document.getElementById('full-list-modal');
        if (fullListModal && (fullListModal.classList.contains('forced-show') || !fullListModal.classList.contains('hidden'))) return;
        if (document.activeElement && (document.activeElement.tagName === 'INPUT' || document.activeElement.tagName === 'TEXTAREA' || document.activeElement.tagName === 'SELECT')) return;

        try {
            const docEl = document.documentElement;
            const req = docEl.requestFullscreen || docEl.webkitRequestFullscreen || docEl.mozRequestFullScreen || docEl.msRequestFullscreen;
            if (req) {
                initialFullscreenRequested = true;
                const p = req.call(docEl, { navigationUI: 'hide' });
                if (p && p.then) {
                    p.then(() => {
                        needsResumeFullscreen = false;
                    }).catch(() => {
                        try {
                            const p2 = req.call(docEl);
                            if (p2 && p2.then) {
                                p2.then(() => { needsResumeFullscreen = false; }).catch(() => {});
                            }
                        } catch(e) {}
                    });
                }
            }
        } catch (e) {}
    }

    // When returning from minimizing, sync theme color and restore layout cleanly without flashing black
    function handleResumeFullscreen() {
        if (!isMobileDevice()) return;
        const pLoad = document.getElementById('page-loading');
        if (pLoad && pLoad.classList.contains('active') && !window._gatewayPassed) return;
        
        if (window.MorphemeAudioBridge && window.MorphemeAudioBridge.postMessage) {
            try {
                window.MorphemeAudioBridge.postMessage(JSON.stringify({ action: 'hideSystemBars' }));
            } catch(e) {}
        }

        if (typeof window.syncThemeColorMeta === 'function') {
            window.syncThemeColorMeta();
        }
        if (typeof scheduleMobileViewportRecovery === 'function') {
            scheduleMobileViewportRecovery();
            setTimeout(scheduleMobileViewportRecovery, 100);
            setTimeout(scheduleMobileViewportRecovery, 300);
            setTimeout(scheduleMobileViewportRecovery, 600);
        }
    }

    document.addEventListener('pointerdown', (e) => {
        if (e && e.target && e.target.closest && e.target.closest('input, textarea, select, [contenteditable]')) return;
        if (window.MorphemeAudioBridge && window.MorphemeAudioBridge.postMessage) {
            try {
                window.MorphemeAudioBridge.postMessage(JSON.stringify({ action: 'hideSystemBars' }));
            } catch(e) {}
        }
    }, { passive: true, capture: true });

    // In mobile browsers (e.g. Chrome), if fullscreen was lost (Back button, page reload,
    // returning from background, or closing Full List modal), re-request fullscreen on the
    // next user tap so the status bar and browser chrome stay hidden.
    document.addEventListener('click', () => {
        if (!isMobileDevice()) return;
        if (window.MorphemeAudioBridge || window.MorphemeFilePicker) return;
        if (!window._gatewayPassed) return;
        if (!document.fullscreenElement && !document.webkitFullscreenElement) {
            attemptFullscreen(true);
        }
    }, { passive: true, capture: true });

    document.addEventListener('fullscreenchange', () => {
        if (typeof window.checkBoardOverflow === 'function') {
            requestAnimationFrame(() => window.checkBoardOverflow());
            setTimeout(() => window.checkBoardOverflow(), 150);
        }
    });

    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') {
            handleResumeFullscreen();
        }
    });
    window.addEventListener('pageshow', handleResumeFullscreen, { passive: true });

    window.triggerMobileFullscreen = function(force) {
        attemptFullscreen(force !== false);
    };
    window.exitFullscreenForKeyboard = exitFullscreenForKeyboard;
    window.handleResumeFullscreen = handleResumeFullscreen;
})();

// Export utility for other files
window.updateManualToolState = function () {
    const manualBtn = document.querySelector('.tool-nav-btn[data-tool="manual"]');
    if (manualBtn) {
        const inRoom = !!window.currentRoomId;
        // Also check if Play button is active (implies potential room session, though primarily currentRoomId matters)
        // Restoring strict disable if in room:
        if (inRoom) {
            manualBtn.style.display = 'none';
        } else {
            manualBtn.style.display = '';
        }
    }
};

// Global Idle Logout (24 Hours)
(function () {
    let idleSeconds = 0;
    const idleLimit = 86400; // 86400s = 24 Hours

    function resetIdle() {
        idleSeconds = 0;
    }

    // Interaction resets the timer
    window.addEventListener('mousemove', resetIdle, { passive: true });
    window.addEventListener('mousedown', resetIdle, { passive: true });
    window.addEventListener('keydown', resetIdle, { passive: true });
    window.addEventListener('touchstart', resetIdle, { passive: true });
    window.addEventListener('scroll', resetIdle, { passive: true });

    setInterval(() => {
        // If the tab is hidden, we increment faster or just treat as idle
        // But the user's rule says "if idle for longer than an hour"
        idleSeconds++;

        if (idleSeconds >= idleLimit) {
            // Check if we are actually logged in (currentUser is set in app.js context)
            if (window.currentUser || localStorage.getItem('morpheme_username')) {
                console.log("[IdleLogout] User inactive for 24 hours. Logging out.");
                handleLogout();
            }
        }
    }, 1000);
})();

window.checkLobbyNotice = async function() {
    if (window._lobbyNoticeShownThisSession) {
        console.debug('[LobbyNotice] Already checked/shown this session.');
        return;
    }
    
    try {
        const res = await fetch('/api/mods/lobby-notice');
        const data = await res.json();
        
        if (data && data.notice && data.notice.trim() !== '') {
             const viewedId = localStorage.getItem('morpheme_read_notice_id');
             const currentId = String(data.notice_id);
             
             console.info(`[LobbyNotice] Current: ${currentId}, Local: ${viewedId}`);
             
             if (viewedId !== currentId) {
                  console.info(`[LobbyNotice] Version mismatch - showing alert.`);
                  window.showAlertModal("Morpheme News & Notices", data.notice);
                  
                  localStorage.setItem('morpheme_read_notice_id', currentId);
                  window._lobbyNoticeShownThisSession = true;
             } else {
                  console.info(`[LobbyNotice] Versions match (${currentId}). Skipping.`);
                  window._lobbyNoticeShownThisSession = true;
             }
        } else {
             window._lobbyNoticeShownThisSession = true;
        }
    } catch (e) {
        console.warn('[LobbyNotice] Failed to check notice:', e);
    }
};


// UI Feedback Helpers
window.showLoadingOverlay = function(message = 'Loading...', autoHideMs = null) {
    let overlay = document.getElementById('global-loading-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'global-loading-overlay';
        overlay.innerHTML = '<div class="loading-spinner"></div><div id="loading-message">' + message + '</div>';
        document.body.appendChild(overlay);
    } else {
        const msgEl = overlay.querySelector('#loading-message');
        if (msgEl) msgEl.textContent = message;
    }
    overlay.classList.remove('hidden');
    overlay.style.setProperty('display', 'flex', 'important');
    overlay.style.setProperty('opacity', '1', 'important');
    overlay.style.setProperty('visibility', 'visible', 'important');
    overlay.style.setProperty('pointer-events', 'auto', 'important');
    void overlay.offsetHeight;
    if (window._loadingOverlayTimeout) {
        clearTimeout(window._loadingOverlayTimeout);
        window._loadingOverlayTimeout = null;
    }
    const isEntering = !!(window._isEnteringRoom || window._isCreatingRoom || window._isStartingSoloMatch);
    const timeoutDuration = (typeof autoHideMs === 'number' && autoHideMs > 0) ? autoHideMs : (isEntering ? 120000 : 45000);
    window._loadingOverlayTimeout = setTimeout(() => {
        window._isEnteringRoom = false;
        window._isCreatingRoom = false;
        window._isStartingSoloMatch = false;
        if (window.hideLoadingOverlay) window.hideLoadingOverlay(true);
    }, timeoutDuration);
};

window.hideLoadingOverlay = function(force = false) {
    if (!force && (window._isEnteringRoom || window._isCreatingRoom || window._isStartingSoloMatch)) {
        return; // Refuse to hide while actively waiting for room entry
    }
    if (window._loadingOverlayTimeout) {
        clearTimeout(window._loadingOverlayTimeout);
        window._loadingOverlayTimeout = null;
    }
    const overlay = document.getElementById('global-loading-overlay');
    if (overlay) {
        overlay.classList.add('hidden');
        overlay.style.setProperty('display', 'none', 'important');
    }
};

window.loadFAQUserCounts = async function() {
    // User counts moved from FAQ to Tools -> Player Activity & Stats
};

window.loadFAQDictionaryStats = async function() {
    try {
        const response = await fetch('/api/stats/dictionary');
        if (response.ok) {
            const data = await response.json();
            
            // 1. Total counts
            const nwlTotalEl = document.getElementById('faq-nwl-total');
            const cswTotalEl = document.getElementById('faq-csw-total');
            const awTotalEl = document.getElementById('faq-aw-total');
            const longTotalEl = document.getElementById('faq-long-total');
            
            if (nwlTotalEl) nwlTotalEl.textContent = (data.nwl_total || 0).toLocaleString();
            if (cswTotalEl) cswTotalEl.textContent = (data.csw_total || 0).toLocaleString();
            if (awTotalEl) awTotalEl.textContent = (data.aw_total || 0).toLocaleString();
            if (longTotalEl) longTotalEl.textContent = (data.long_total || 0).toLocaleString();
            
            // 2. Length breakdown table body
            const tbody = document.getElementById('faq-dict-stats-tbody');
            if (tbody) {
                let html = '';
                
                // Length ranges: 2 to 15, then 16+
                const lengths = [];
                for (let i = 2; i <= 15; i++) {
                    lengths.push(String(i));
                }
                lengths.push('16+');
                
                lengths.forEach(len => {
                    const nwlCount = data.nwl_dist[len] || 0;
                    const cswCount = data.csw_dist[len] || 0;
                    const awCount = data.aw_dist[len] || 0;
                    const longCount = data.long_dist[len] || 0;
                    
                    const lenLabel = len === '16+' ? '16+ Letters' : `${len} Letters`;
                    
                    html += `
                        <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.05);">
                            <td style="padding: 8px 10px; text-align: left; font-weight: 600; opacity: 0.8;">${lenLabel}</td>
                            <td style="padding: 8px 10px; font-weight: ${nwlCount > 0 ? '700' : 'normal'}; color: ${nwlCount > 0 ? '#60a5fa' : 'inherit'};">${nwlCount.toLocaleString()}</td>
                            <td style="padding: 8px 10px; font-weight: ${cswCount > 0 ? '700' : 'normal'}; color: ${cswCount > 0 ? '#fbbf24' : 'inherit'};">${cswCount.toLocaleString()}</td>
                            <td style="padding: 8px 10px; font-weight: ${awCount > 0 ? '700' : 'normal'}; color: ${awCount > 0 ? '#c084fc' : 'inherit'};">${awCount.toLocaleString()}</td>
                            <td style="padding: 8px 10px; font-weight: ${longCount > 0 ? '700' : 'normal'}; color: ${longCount > 0 ? '#f87171' : 'inherit'};">${longCount.toLocaleString()}</td>
                        </tr>
                    `;
                });
                
                tbody.innerHTML = html;
            }
        }
    } catch (e) {
        console.error('[loadFAQDictionaryStats] Error fetching dictionary stats:', e);
    }
};

// Activity timestamp tracker to support silence on > 1 hour return
function touchMorphemeActivity() {
    try {
        const now = Date.now().toString();
        localStorage.setItem('morpheme_last_active_time', now);
        localStorage.setItem('morpheme_last_active_timestamp', now);
    } catch(e) {}
}
['mousedown', 'keydown', 'touchstart', 'pointerdown', 'scroll'].forEach(evt => {
    window.addEventListener(evt, touchMorphemeActivity, { passive: true });
});
window.addEventListener('beforeunload', touchMorphemeActivity);
function handleAppVisibilityChange() {
    if (document.visibilityState === 'visible') {
        let last = 0;
        try {
            last = parseInt(localStorage.getItem('morpheme_last_active_time') || localStorage.getItem('morpheme_last_active_timestamp') || '0', 10);
        } catch(e) {}
        touchMorphemeActivity();
        const onPlay = (typeof isOnPlayPage === 'function' && isOnPlayPage()) || !!window.currentRoomId;
        if (!onPlay && typeof window.fetchLobbyStats === 'function') {
            window.fetchLobbyStats('all').catch(() => {});
        }
        try {
            const playIdle = (typeof lastGameInteractionTime === 'number' && lastGameInteractionTime > 0) ? (Date.now() - lastGameInteractionTime) : 0;
            const isExceededTimeout = ((last > 0) && (Date.now() - last >= 10 * 60 * 1000)) || (playIdle >= 10 * 60 * 1000);
            if (isExceededTimeout) {
                const playPage = document.getElementById('page-play');
                const wasOnPlayPage = playPage && !playPage.classList.contains('hidden') && playPage.style.display !== 'none';
                const hasRoom = window.currentRoomId || localStorage.getItem('last_joined_room') || (window.lastGameState && window.lastGameState.room_id);
                const roomStr = String(hasRoom || '');
                const is24h = roomStr.includes('24h') || roomStr.includes('86400') || (window.lastGameState && (window.lastGameState.time_limit >= 7200 || window.lastGameState.game_type === '24h'));

                if (wasOnPlayPage && hasRoom) {
                    if (!is24h && !window.isSpectatorMode) {
                        console.log('[app.js] User returned to non-24h room after >= 10m idle. Invoking ejectToLobby.');
                        if (typeof window.ejectToLobby === 'function') {
                            window.ejectToLobby("inactivity");
                        } else if (typeof window.navigateToPage === 'function') {
                            window.navigateToPage("lobby");
                        }
                    } else {
                        console.log('[app.js] User returned to 24h room or as spectator after >= 10m idle. Exempting from inactivity ejection.');
                    }
                } else {
                    // Stale background session cleanup when not actively in a room
                    if (!is24h && !window.isSpectatorMode) {
                        if (hasRoom && typeof window.leaveCurrentRoom === 'function') {
                            window.leaveCurrentRoom().catch(() => {});
                        }
                        window._suppressInactivityNotice = true;
                        sessionStorage.setItem('morpheme_suppress_inactivity_notice', 'true');
                        localStorage.removeItem('last_joined_room');
                        if (window.currentRoomId) window.currentRoomId = null;
                        if (window.lastGameState) window.lastGameState = null;
                    }
                }
            }
        } catch(e) {}
        if (typeof handleLobbyMusicState === 'function') {
            handleLobbyMusicState();
        }
    }
}
document.addEventListener('visibilitychange', handleAppVisibilityChange);
window.addEventListener('visibilitychange', handleAppVisibilityChange);

// Enforce maximum allowable character count of 100 on all other textboxes not explicitly configured with higher limits
function enforceDefaultInputLimits() {
    const textSelectors = 'input:not([type]), input[type="text"], input[type="password"], input[type="email"], input[type="search"], textarea';
    const elements = document.querySelectorAll(textSelectors);
    elements.forEach(el => {
        // Exempt elements with explicitly permitted higher limits:
        // - Forum post content (2000), forum comment (2000)
        // - Contact message (2000)
        // - Lobby chat (1000), In-game room chat (1000)
        // - Lobby notice (1000), Definition text (1000)
        // - Timeout and Ban reasons (500)
        if (el.id === 'lobby-chat-input' || el.id === 'chat-input' || el.id === 'forum-post-content' || el.id === 'forum-comment-input' ||
            el.id === 'contact-message' || el.id === 'lobby-notice-input' || el.id === 'def-text-input' ||
            el.id === 'timeout-reason-input' || el.id === 'ban-reason-input' || el.id === 'mod-timeout-modal-reason' || el.id === 'mod-ban-modal-reason') {
            return;
        }
        const currentMax = el.getAttribute('maxlength');
        if (!currentMax) {
            el.setAttribute('maxlength', '100');
        } else {
            const parsed = parseInt(currentMax, 10);
            if (isNaN(parsed) || parsed > 100) {
                // If it was higher than 100 and not one of the explicitly allowed inputs, cap it to 100
                el.setAttribute('maxlength', '100');
            }
        }
    });
}

// Universal helper to detect the effective character limit on an element
function getElementCharacterLimit(el) {
    if (!el) return null;
    if (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA') return null;
    
    // Check HTML maxlength attribute or DOM property
    let max = el.getAttribute ? el.getAttribute('maxlength') : null;
    if (max !== null && max !== undefined && max !== '') {
        const parsed = parseInt(max, 10);
        if (!isNaN(parsed) && parsed > 0) return parsed;
    }
    if (typeof el.maxLength === 'number' && el.maxLength > 0 && el.maxLength < 524288) {
        return el.maxLength;
    }
    // Check data-maxlength or data-max-length
    const dataMax = el.getAttribute ? (el.getAttribute('data-maxlength') || el.getAttribute('data-max-length')) : null;
    if (dataMax) {
        const parsed = parseInt(dataMax, 10);
        if (!isNaN(parsed) && parsed > 0) return parsed;
    }
    // Known specific element limits
    if (el.classList && el.classList.contains('rating-input')) return 5;
    if (el.id === 'contact-message' || el.id === 'forum-post-content' || el.id === 'forum-comment-input') return 2000;
    if (el.id === 'lobby-chat-input' || el.id === 'chat-input' || el.id === 'lobby-notice-input' || el.id === 'def-text-input') return 1000;
    if (el.id === 'timeout-reason-input' || el.id === 'ban-reason-input' || el.id === 'mod-timeout-modal-reason' || el.id === 'mod-ban-modal-reason') return 500;
    if (el.id === 'mod-donor-name') return 50;

    return null;
}

// Universal Mobile & Virtual Keyboard Character Limit Enforcement
(function initCharacterLimitEnforcement() {
    function getSelectionLength(el) {
        try {
            if (typeof el.selectionStart === 'number' && typeof el.selectionEnd === 'number') {
                return Math.abs(el.selectionEnd - el.selectionStart);
            }
        } catch (e) {}
        return 0;
    }

    // 1. Intercept beforeinput (Supported on modern iOS Safari, Android Chrome, and desktop)
    // Runs right before characters, suggestions, dictations, or IMEs are committed to the DOM.
    document.addEventListener('beforeinput', function(e) {
        const target = e.target;
        if (!target) return;
        const limit = getElementCharacterLimit(target);
        if (!limit) return;

        const inputType = e.inputType || '';
        
        // Deletions, backspaces, undos, and redos are always permitted
        if (inputType.startsWith('delete') || inputType.startsWith('history')) {
            return;
        }

        const currentVal = target.value || '';
        const currentLen = currentVal.length;
        const selectedLen = getSelectionLength(target);
        const availableCapacity = limit - (currentLen - selectedLen);

        // When inserting text or replacement
        if (e.data) {
            if (availableCapacity <= 0) {
                if (e.cancelable) e.preventDefault();
                return;
            }
            // If incoming string exceeds remaining capacity (e.g. predictive suggestion or dictation chunk)
            if (e.data.length > availableCapacity) {
                if (e.cancelable) e.preventDefault();
                const allowedChunk = e.data.slice(0, availableCapacity);
                if (allowedChunk.length > 0 && typeof target.setRangeText === 'function') {
                    try {
                        const start = target.selectionStart || 0;
                        const end = target.selectionEnd || 0;
                        target.setRangeText(allowedChunk, start, end, 'end');
                        target.dispatchEvent(new Event('input', { bubbles: true }));
                    } catch (err) {}
                }
                return;
            }
        } else if (inputType === 'insertLineBreak' || inputType === 'insertParagraph') {
            // For textareas, inserting a newline counts as 1 char
            if (target.tagName === 'TEXTAREA' && availableCapacity <= 0) {
                if (e.cancelable) e.preventDefault();
            }
        }
    }, true);

    // 2. Intercept keydown (Guards hardware keyboards, desktop, and key events)
    document.addEventListener('keydown', function(e) {
        const target = e.target;
        if (!target) return;
        const limit = getElementCharacterLimit(target);
        if (!limit) return;

        // Allow navigation, deletion, shortcuts
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (['Backspace', 'Delete', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'Tab', 'Escape'].includes(e.key)) {
            return;
        }
        // Enter key on single-line inputs is form/action submission, not character insertion
        if (e.key === 'Enter') {
            if (target.tagName === 'INPUT') return;
            // On textarea, Enter inserts a newline
            const selectedLen = getSelectionLength(target);
            if ((target.value || '').length - selectedLen >= limit) {
                e.preventDefault();
            }
            return;
        }

        // Printable characters have length 1
        if (e.key && e.key.length === 1) {
            const selectedLen = getSelectionLength(target);
            if ((target.value || '').length - selectedLen >= limit) {
                e.preventDefault();
            }
        }
    }, true);

    // 3. Intercept paste
    document.addEventListener('paste', function(e) {
        const target = e.target;
        if (!target) return;
        const limit = getElementCharacterLimit(target);
        if (!limit) return;

        const pastedText = (e.clipboardData || window.clipboardData)?.getData('text') || '';
        if (!pastedText) return;

        const currentVal = target.value || '';
        const selectedLen = getSelectionLength(target);
        const availableCapacity = limit - (currentVal.length - selectedLen);

        if (availableCapacity <= 0) {
            e.preventDefault();
            return;
        }

        if (pastedText.length > availableCapacity) {
            e.preventDefault();
            const allowedChunk = pastedText.slice(0, availableCapacity);
            if (allowedChunk.length > 0 && typeof target.setRangeText === 'function') {
                try {
                    const start = target.selectionStart || 0;
                    const end = target.selectionEnd || 0;
                    target.setRangeText(allowedChunk, start, end, 'end');
                    target.dispatchEvent(new Event('input', { bubbles: true }));
                } catch (err) {}
            }
        }
    }, true);

    // 4. Capture-phase input clamp fallback (Catches autocorrect, Gboard swipe, voice dictation, drag & drop)
    document.addEventListener('input', function(e) {
        const target = e.target;
        if (!target) return;
        const limit = getElementCharacterLimit(target);
        if (!limit) return;

        if (target.value && target.value.length > limit) {
            const start = target.selectionStart;
            const end = target.selectionEnd;
            target.value = target.value.slice(0, limit);
            if (typeof start === 'number' && typeof end === 'number') {
                const newPos = Math.min(start, limit);
                try {
                    target.setSelectionRange(newPos, newPos);
                } catch (err) {}
            }
        }
    }, true);

    // 5. IME compositionend clamp fallback
    document.addEventListener('compositionend', function(e) {
        const target = e.target;
        if (!target) return;
        const limit = getElementCharacterLimit(target);
        if (!limit) return;

        if (target.value && target.value.length > limit) {
            target.value = target.value.slice(0, limit);
        }
    }, true);
})();

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', enforceDefaultInputLimits);
} else {
    enforceDefaultInputLimits();
}

// Observe any dynamically inserted inputs/modals in the DOM
if (typeof MutationObserver !== 'undefined') {
    const _inputLimitObserver = new MutationObserver((mutations) => {
        let shouldEnforce = false;
        for (const m of mutations) {
            if (m.addedNodes && m.addedNodes.length > 0) {
                shouldEnforce = true;
                break;
            }
        }
        if (shouldEnforce) {
            enforceDefaultInputLimits();
        }
    });
    try {
        _inputLimitObserver.observe(document.body || document.documentElement, { childList: true, subtree: true });
    } catch(e) {}
}

// FAQ Copy Email Utility
window.copyFAQEmail = function(btn) {
    const email = 'jeffbabiak@outlook.com';
    const originalText = btn.textContent;
    const onSuccess = () => {
        btn.textContent = 'Copied!';
        btn.style.borderColor = '#10b981';
        btn.style.color = '#10b981';
        setTimeout(() => {
            btn.textContent = originalText;
            btn.style.borderColor = '';
            btn.style.color = '';
        }, 2000);
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(email).then(onSuccess).catch(() => {
            fallbackCopy(email, onSuccess);
        });
    } else {
        fallbackCopy(email, onSuccess);
    }
};

function fallbackCopy(text, cb) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.top = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
        document.execCommand('copy');
        if (cb) cb();
    } catch (e) {
        console.error('Fallback copy failed:', e);
    }
    document.body.removeChild(ta);
}

// =============================================================================
// IN-APP WIKIPEDIA MODAL (ZERO TAB-SWITCH / PRESERVES FULLSCREEN CANVAS)
// =============================================================================
(function _setupInAppWikipediaModal() {
    window._wikiSummaryCache = window._wikiSummaryCache || new Map();

    window.openWikipediaModal = async function(title, fallbackUrl = '', word = '') {
        const modal = document.getElementById('wikipedia-article-modal');
        if (!modal) return;

        const titleEl = document.getElementById('wiki-modal-title');
        const descEl = document.getElementById('wiki-modal-description');
        const extractEl = document.getElementById('wiki-modal-extract');
        const bulletsEl = document.getElementById('wiki-modal-bullets');
        const imgWrap = document.getElementById('wiki-modal-image-wrap');
        const imgEl = document.getElementById('wiki-modal-image');
        const loadingEl = document.getElementById('wiki-modal-loading');
        const contentEl = document.getElementById('wiki-modal-content');

        const cleanTitle = (title || 'Wikipedia').trim();
        if (titleEl) titleEl.textContent = cleanTitle;
        if (descEl) descEl.textContent = '';
        if (extractEl) extractEl.textContent = '';
        if (bulletsEl) {
            bulletsEl.innerHTML = '';
            bulletsEl.style.display = 'none';
        }
        if (imgWrap && imgEl) {
            imgWrap.style.display = 'none';
            imgEl.src = '';
        }
        if (loadingEl) loadingEl.style.display = 'flex';
        if (contentEl) contentEl.style.display = 'none';

        if (modal.parentElement !== document.body || document.body.lastElementChild !== modal) {
            document.body.appendChild(modal);
        }
        modal.classList.remove('hidden');
        modal.classList.add('forced-show');
        modal.style.display = 'flex';
        modal.style.setProperty('z-index', '2147483647', 'important');
        window._hasPriorityModal = true;

        const cleanWord = (word || '').trim();
        const cacheKey = (cleanTitle + '|' + cleanWord).toLowerCase();
        let data = window._wikiSummaryCache.get(cacheKey);

        if (!data) {
            try {
                const wordParam = cleanWord ? `&word=${encodeURIComponent(cleanWord)}` : '';
                const resp = await fetch(`/api/wikipedia_summary?title=${encodeURIComponent(cleanTitle)}${wordParam}`);
                if (resp.ok) {
                    data = await resp.json();
                    if (data && !data.error) {
                        window._wikiSummaryCache.set(cacheKey, data);
                    }
                }
            } catch (err) {
                console.warn('[Wikipedia Modal] Summary fetch error:', err);
            }
        }

        if (loadingEl) loadingEl.style.display = 'none';
        if (contentEl) contentEl.style.display = 'block';

        if (data && data.is_proper_only) {
            if (titleEl) titleEl.textContent = data.title || cleanTitle;
            if (descEl) {
                descEl.textContent = data.description || 'Proper Noun Filter';
                descEl.style.display = 'block';
            }
            if (imgWrap) imgWrap.style.display = 'none';
            if (bulletsEl) bulletsEl.style.display = 'none';
            if (extractEl) {
                extractEl.innerHTML = `<div style="padding: 14px 16px; background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 8px; color: var(--text-primary); font-size: 0.95rem; line-height: 1.55;">${data.extract}</div>`;
            }
        } else if (data && (data.extract || data.description || (data.bullets && data.bullets.length))) {
            if (titleEl && data.title) titleEl.textContent = data.title;
            if (descEl) {
                if (data.description) {
                    descEl.textContent = data.description;
                    descEl.style.display = 'block';
                } else {
                    descEl.style.display = 'none';
                }
            }
            if (imgWrap && imgEl) {
                if (data.thumbnail) {
                    imgEl.src = data.thumbnail;
                    imgWrap.style.display = 'block';
                } else {
                    imgWrap.style.display = 'none';
                }
            }
            if (extractEl) {
                extractEl.textContent = data.extract || '';
            }
            if (bulletsEl && data.bullets && data.bullets.length) {
                bulletsEl.innerHTML = '';
                data.bullets.forEach(b => {
                    const li = document.createElement('li');
                    li.textContent = b;
                    bulletsEl.appendChild(li);
                });
                bulletsEl.style.display = 'flex';
            }
        } else {
            // Graceful fallback
            if (descEl) descEl.style.display = 'none';
            if (imgWrap) imgWrap.style.display = 'none';
            if (extractEl) {
                extractEl.innerHTML = `<p style="margin: 10px 0; opacity: 0.85;">Wikipedia article available for <strong>${cleanTitle}</strong>.</p>`;
            }
        }
    };

    window.closeWikipediaModal = function() {
        const modal = document.getElementById('wikipedia-article-modal');
        if (!modal) return;
        modal.classList.add('hidden');
        modal.classList.remove('forced-show');
        modal.style.display = 'none';
        window._hasPriorityModal = false;
    };

    // Close on overlay backdrop tap or Esc key
    document.addEventListener('DOMContentLoaded', () => {
        const modal = document.getElementById('wikipedia-article-modal');
        if (modal) {
            modal.addEventListener('click', (e) => {
                if (e.target === modal) {
                    window.closeWikipediaModal();
                }
            });
        }
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            const modal = document.getElementById('wikipedia-article-modal');
            if (modal && !modal.classList.contains('hidden') && modal.style.display !== 'none') {
                window.closeWikipediaModal();
            }
        }
    });

    // Prevent Android / Password Manager Autofill from suggesting saved logins on non-auth inputs
    const AUTH_AUTOFILL_IDS = new Set([
        'signin-username', 'signin-password',
        'signup-username', 'signup-password', 'signup-confirm-password', 'signup-password-confirm',
        'signup-email', 'signup-verification-code',
        'pwd-current', 'pwd-new', 'pwd-confirm'
    ]);
    function suppressAutofillOnInput(el) {
        if (!el || (el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA')) return;
        const type = (el.getAttribute('type') || '').toLowerCase();
        if (type === 'password' || type === 'email' || type === 'hidden' || type === 'checkbox' || type === 'radio' || type === 'file' || AUTH_AUTOFILL_IDS.has(el.id)) return;
        if (el.getAttribute('autocomplete') !== 'off') el.setAttribute('autocomplete', 'off');
        if (!el.hasAttribute('data-lpignore')) el.setAttribute('data-lpignore', 'true');
        if (!el.hasAttribute('data-1p-ignore')) el.setAttribute('data-1p-ignore', 'true');
        if (!el.hasAttribute('data-form-type')) el.setAttribute('data-form-type', 'other');
        if (!el.hasAttribute('aria-autocomplete')) el.setAttribute('aria-autocomplete', 'none');
    }
    function applyNonAuthAutofillSuppression() {
        document.querySelectorAll('input, textarea').forEach(suppressAutofillOnInput);
        const isLoginPage = document.getElementById('page-login')?.classList.contains('active');
        if (!isLoginPage && window.MorphemeAudioBridge && window.MorphemeAudioBridge.postMessage) {
            try {
                window.MorphemeAudioBridge.postMessage(JSON.stringify({
                    action: 'setAutofillEnabled',
                    enabled: false
                }));
            } catch (e) {}
        }
    }
    document.addEventListener('DOMContentLoaded', applyNonAuthAutofillSuppression);
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') {
            applyNonAuthAutofillSuppression();
        }
    });
    window.addEventListener('pageshow', applyNonAuthAutofillSuppression, { passive: true });
    document.addEventListener('focusin', (e) => {
        suppressAutofillOnInput(e.target);
    }, { passive: true, capture: true });

    // Native Android WebView keyboard inset bridge (avoids resizing SurfaceView/decorView)
    window._nativeKeyboardInset = 0;
    window.getEffectiveViewportHeight = function() {
        const baseH = window.visualViewport ? window.visualViewport.height : window.innerHeight;
        const kb = window._nativeKeyboardInset || 0;
        return kb > 0 ? Math.max(200, Math.min(baseH, window.innerHeight - kb)) : baseH;
    };
    window._setNativeKeyboardInset = function(px) {
        const kb = Math.max(0, Number(px) || 0);
        window._nativeKeyboardInset = kb;
        document.documentElement.style.setProperty('--native-kb-inset', kb + 'px');
        document.body.classList.toggle('native-kb-open', kb > 0);
        window.dispatchEvent(new CustomEvent('nativekeyboardchange', { detail: { height: kb } }));
        if (kb > 0) {
            const active = document.activeElement;
            const fixedBottomIds = new Set([
                'unscramble-guess-input', 'chat-input', 'lobby-chat-input',
                'forum-comment-input', 'forum-reply-popup-input',
                'signin-captcha', 'signup-captcha'
            ]);
            if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA') && !fixedBottomIds.has(active.id)) {
                requestAnimationFrame(() => {
                    try {
                        const rect = active.getBoundingClientRect();
                        const visibleBottom = window.innerHeight - kb - 16;
                        if (rect.bottom > visibleBottom) {
                            active.scrollIntoView({ behavior: 'auto', block: 'center' });
                        }
                    } catch (e) {}
                });
            }
        }
    };
})();

console.log('app.js fully loaded - version with UI optimizations');

