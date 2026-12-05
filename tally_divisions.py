import os
import json
import random
import fcntl
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_PATH = os.path.join(BASE_DIR, 'dictionaries', 'word_stats.json')
CONFIG_PATH = os.path.join(BASE_DIR, 'dictionaries', 'tally_difficulty_config.json')
NWL_PATH = os.path.join(BASE_DIR, 'dictionaries', 'NWL.txt')

# Standard Morpheme / Boggle base points by length
BASE_POINTS = {
    1: 0, 2: 0,
    3: 1, 4: 1,
    5: 2,
    6: 3,
    7: 5,
    8: 9,
    9: 13,
    10: 17,
    11: 21,
    12: 25,
    13: 29,
    14: 33,
    15: 37
}

DEFAULT_CONFIG = {
    "use_tally_divisions": False,
    "hard_thresholds": {
        "5": 2,  # Rare division of 2
        "6": 2,  # 2nd and 3rd divisions (Divs 2, 3 of 3)
        "7": 3,  # Rarest 3 divisions (Divs 3, 4, 5 of 5)
        "8": 3,  # Rarest 3 divisions (Divs 3, 4, 5 of 5)
        "9": 3,  # Rarest 3 divisions (Divs 3, 4, 5 of 5)
        "10": 1,  # All 10L+ are considered hard
        "11": 1,
        "12": 1,
        "13": 1,
        "14": 1,
        "15": 1
    },
    "list_bonuses": {
        "NWL": 0,
        "CSW_ONLY": 1,
        "AW": 2
    }
}

def get_base_points(length: int) -> int:
    """Return default base points for a given word length."""
    if length <= 2:
        return 0
    if length in BASE_POINTS:
        return BASE_POINTS[length]
    # For words longer than 15 letters: 4 points per additional letter
    return 37 + (length - 15) * 4

def get_num_divisions(length: int) -> int:
    """
    Return number of divisions for a given word length.
    Rule:
    - 3L and 4L: Divisions concept does not apply (returns 1).
    - 5L: (3 - 2) + 1 = 2 divisions
    - 6L: (5 - 3) + 1 = 3 divisions
    - 7L+: (next_base - cur_base) + 1 = 5 divisions (including 8L, 9L, 10L, 15L, 20L+)
    """
    if length <= 4:
        return 1
    if length == 5:
        return 2
    if length == 6:
        return 3
    return 5

def get_max_points(length: int) -> int:
    """Return maximum points a word of given length can receive in the rarest division."""
    if length <= 4:
        return get_base_points(length)
    return get_base_points(length) + get_num_divisions(length) - 1

# In-memory cache for word_stats.json
_STATS_CACHE = {}
_STATS_MTIME = 0
_STATS_MAX_BY_LEN = {}
_STATS_BY_LEN = {}
_STATS_MAX_BY_LIST_AND_LEN = {}
_STATS_LIST_INDEXED_READY = False

def _get_word_list_key(word: str) -> str:
    """Return mutually exclusive Word List key ('NWL', 'CSW_ONLY', or 'AW') for a word."""
    w = str(word or '').strip().upper()
    if not w:
        return 'NWL'
    try:
        from word_validator import word_validator
        word_validator.ensure_csw_loaded()
        if w in word_validator.nwl_words:
            return 'NWL'
        if w in word_validator.csw_words:
            return 'CSW_ONLY'
        if w in word_validator.added_words:
            return 'AW'
    except Exception:
        pass
    return 'NWL'

def _rebuild_stats_indices(stats: dict):
    global _STATS_MAX_BY_LEN, _STATS_BY_LEN, _STATS_MAX_BY_LIST_AND_LEN, _STATS_LIST_INDEXED_READY
    max_counts = {}
    by_len = {}
    max_by_list_len = {}
    wv = None
    try:
        from word_validator import word_validator
        word_validator.ensure_csw_loaded()
        wv = word_validator
    except Exception:
        wv = None

    nwl_set = wv.nwl_words if wv else None
    csw_set = wv.csw_words if wv else None
    aw_set = wv.added_words if wv else None

    for w, c in stats.items():
        if isinstance(c, (int, float)) and c > 0:
            l = len(w)
            ic = int(c)
            if ic > max_counts.get(l, 0):
                max_counts[l] = ic
            if 5 <= l <= 9:
                by_len.setdefault(l, []).append(w)
            if wv is not None:
                if w in nwl_set:
                    lk = 'NWL'
                elif w in csw_set:
                    lk = 'CSW_ONLY'
                elif w in aw_set:
                    lk = 'AW'
                else:
                    lk = 'NWL'
                if ic > max_by_list_len.get((lk, l), 0):
                    max_by_list_len[(lk, l)] = ic

    _STATS_MAX_BY_LEN = max_counts
    _STATS_BY_LEN = by_len
    _STATS_MAX_BY_LIST_AND_LEN = max_by_list_len
    _STATS_LIST_INDEXED_READY = (wv is not None)

def _is_legit_word(w: str) -> bool:
    """Helper to verify if a word actually exists in any official dictionary (or added words)."""
    if not w or not isinstance(w, str):
        return False
    try:
        import word_validator
        return word_validator.is_valid_word(w, 'NWL', True) or word_validator.is_valid_word(w, 'CSW', True)
    except Exception:
        return True

_STATS_LAST_CHECK = 0.0

def get_word_stats() -> dict:
    """Thread-safe read of word_stats.json with mtime caching (stat throttled to 1s)."""
    global _STATS_CACHE, _STATS_MTIME, _STATS_MAX_BY_LEN, _STATS_LAST_CHECK
    try:
        now = time.time()
        if _STATS_CACHE and (now - _STATS_LAST_CHECK) < 1.0:
            return _STATS_CACHE
        _STATS_LAST_CHECK = now
        if not os.path.exists(STATS_PATH):
            return {}
        mtime = os.path.getmtime(STATS_PATH)
        if mtime != _STATS_MTIME or not _STATS_CACHE:
            with open(STATS_PATH, 'r') as f:
                _STATS_CACHE = json.load(f)
            _STATS_MTIME = mtime
            _rebuild_stats_indices(_STATS_CACHE)
    except Exception as e:
        print(f"[TallyDivisions] Error reading word stats: {e}")
    return _STATS_CACHE

def get_max_count_by_length(length: int, list_key: str = None) -> int:
    """Get the highest find count among all words of the specified length (and optional word list)."""
    stats = get_word_stats()
    if list_key:
        if not _STATS_LIST_INDEXED_READY and stats:
            _rebuild_stats_indices(stats)
        return _STATS_MAX_BY_LIST_AND_LEN.get((list_key, length), 0)
    return _STATS_MAX_BY_LEN.get(length, 0)

def sync_word_stats_from_db(db_path: str = None, tally_log_path: str = None) -> int:
    """
    Ensure word_stats.json accurately reflects all finds strictly from authenticated
    registered users in morpheme.db (user_word_tallies and word_finds).
    Guarantees Word Charts (Dynamic Word Lookup), Find Count, and database tallies
    share a single unified source of truth.
    """
    return rebuild_word_stats_from_db(db_path)

def rebuild_word_stats_from_db(db_path: str = None) -> int:
    """
    Completely recompute word_stats.json strictly from authenticated, non-banned
    registered users in morpheme.db (user_word_tallies and word_finds).
    Any words contributed by banned users or non-legitimate sources are wiped clean,
    instantly restoring affected words back to their rightful high-rarity divisions.
    """
    import sqlite3
    global _STATS_CACHE, _STATS_MTIME, _STATS_MAX_BY_LEN
    if not db_path:
        db_path = os.path.join(BASE_DIR, 'morpheme.db')
    if not os.path.exists(STATS_PATH):
        return 0

    target_counts = {}
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path, timeout=30)
            c = conn.cursor()
            tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            
            # Primary: Read authentic user word tallies (non-guest, non-banned users only)
            if 'user_word_tallies' in tables:
                for w, cnt in c.execute("""
                    SELECT uwt.word, SUM(uwt.find_count) FROM user_word_tallies uwt
                    JOIN users u ON uwt.user_id = u.id
                    WHERE u.username NOT LIKE 'Guest_%'
                    GROUP BY uwt.word
                """).fetchall():
                    if w and cnt:
                        w_up = str(w).strip().upper()
                        if _is_legit_word(w_up):
                            target_counts[w_up] = int(cnt)
            
            # Fallback/supplement: word_finds if user_word_tallies didn't cover it
            if 'word_finds' in tables:
                for w, cnt in c.execute("""
                    SELECT wf.word, COUNT(*) FROM word_finds wf
                    JOIN users u ON wf.user_id = u.id
                    WHERE u.username NOT LIKE 'Guest_%'
                      AND (wf.room_id IS NULL OR (wf.room_id NOT LIKE '%24h%' AND wf.room_id NOT LIKE '%86400%' AND wf.room_id NOT LIKE '%solo%'))
                    GROUP BY wf.word
                """).fetchall():
                    if w and cnt:
                        w_up = str(w).strip().upper()
                        if _is_legit_word(w_up):
                            target_counts[w_up] = max(target_counts.get(w_up, 0), int(cnt))
                        
            conn.close()
        except Exception as e:
            print(f"[TallyDivisions] Warning reading database in rebuild_word_stats: {e}")

    try:
        with open(STATS_PATH, 'r+', encoding='utf-8') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                stats = json.load(f)
            except Exception:
                stats = {}

            # Zero out any words not in target_counts
            for w in list(stats.keys()):
                if w not in target_counts:
                    stats[w] = 0
            # Set exact counts for legitimate words
            for w, cnt in target_counts.items():
                stats[w] = cnt

            f.seek(0)
            f.truncate()
            json.dump(stats, f)
            f.flush()
            os.fsync(f.fileno())
            _STATS_CACHE = stats
            _STATS_MTIME = os.path.getmtime(STATS_PATH)
            _rebuild_stats_indices(stats)
            fcntl.flock(f, fcntl.LOCK_UN)
            print(f"[TallyDivisions] Rebuilt word_stats.json with {len(target_counts)} authentic words.")
            return len(target_counts)
    except Exception as e:
        print(f"[TallyDivisions] Error in rebuild_word_stats_from_db: {e}")
        return 0

# Configuration storage & retrieval
_CONFIG_CACHE = None
_CONFIG_MTIME = 0
_CONFIG_LAST_CHECK = 0.0

def get_tally_config() -> dict:
    """Get the current configuration for tally difficulty and thresholds (stat throttled to 1s)."""
    global _CONFIG_CACHE, _CONFIG_MTIME, _CONFIG_LAST_CHECK
    try:
        now = time.time()
        if _CONFIG_CACHE is not None and (now - _CONFIG_LAST_CHECK) < 1.0:
            return _CONFIG_CACHE
        _CONFIG_LAST_CHECK = now
        if not os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'w') as f:
                json.dump(DEFAULT_CONFIG, f, indent=2)
            _CONFIG_CACHE = json.loads(json.dumps(DEFAULT_CONFIG))
            _CONFIG_MTIME = os.path.getmtime(CONFIG_PATH)
            return _CONFIG_CACHE

        mtime = os.path.getmtime(CONFIG_PATH)
        if mtime != _CONFIG_MTIME or _CONFIG_CACHE is None:
            with open(CONFIG_PATH, 'r') as f:
                _CONFIG_CACHE = json.load(f)
            _CONFIG_MTIME = mtime
            # Ensure all keys exist
            if 'use_tally_divisions' not in _CONFIG_CACHE:
                _CONFIG_CACHE['use_tally_divisions'] = False
            if 'hard_thresholds' not in _CONFIG_CACHE:
                _CONFIG_CACHE['hard_thresholds'] = dict(DEFAULT_CONFIG['hard_thresholds'])
            else:
                for k, v in DEFAULT_CONFIG['hard_thresholds'].items():
                    if k not in _CONFIG_CACHE['hard_thresholds']:
                        _CONFIG_CACHE['hard_thresholds'][k] = v
            if 'list_bonuses' not in _CONFIG_CACHE or not isinstance(_CONFIG_CACHE['list_bonuses'], dict):
                _CONFIG_CACHE['list_bonuses'] = dict(DEFAULT_CONFIG['list_bonuses'])
            else:
                for k, v in DEFAULT_CONFIG['list_bonuses'].items():
                    if k not in _CONFIG_CACHE['list_bonuses']:
                        _CONFIG_CACHE['list_bonuses'][k] = v
    except Exception as e:
        print(f"[TallyDivisions] Error reading config: {e}")
        return json.loads(json.dumps(DEFAULT_CONFIG))
    return _CONFIG_CACHE

def set_tally_config(new_config: dict, username: str) -> tuple[bool, str]:
    """Persist new configuration. Enforces that only 'jeffb' can toggle or modify settings."""
    if not username or str(username).strip().lower() != 'jeffb':
        return False, "Unauthorized: Only jeffb can modify Tally Divisions settings."

    global _CONFIG_CACHE, _CONFIG_MTIME
    try:
        cur_cfg = get_tally_config()
        if 'use_tally_divisions' in new_config:
            cur_cfg['use_tally_divisions'] = bool(new_config['use_tally_divisions'])
        if 'hard_thresholds' in new_config and isinstance(new_config['hard_thresholds'], dict):
            for k, v in new_config['hard_thresholds'].items():
                try:
                    cur_cfg['hard_thresholds'][str(k)] = int(v)
                except (ValueError, TypeError):
                    pass
        if 'list_bonuses' in new_config and isinstance(new_config['list_bonuses'], dict):
            if 'list_bonuses' not in cur_cfg or not isinstance(cur_cfg['list_bonuses'], dict):
                cur_cfg['list_bonuses'] = dict(DEFAULT_CONFIG['list_bonuses'])
            for k, v in new_config['list_bonuses'].items():
                key_norm = str(k).strip().upper()
                if key_norm in ('NWL', 'CSW_ONLY', 'AW'):
                    try:
                        cur_cfg['list_bonuses'][key_norm] = max(0, int(v))
                    except (ValueError, TypeError):
                        pass

        with open(CONFIG_PATH, 'w') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            json.dump(cur_cfg, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
            fcntl.flock(f, fcntl.LOCK_UN)

        _CONFIG_CACHE = cur_cfg
        _CONFIG_MTIME = os.path.getmtime(CONFIG_PATH)
        print(f"[TallyDivisions] Config updated by jeffb: use_tally={cur_cfg['use_tally_divisions']}")
        return True, "Settings saved successfully."
    except Exception as e:
        print(f"[TallyDivisions] Error saving config: {e}")
        return False, str(e)

def is_tally_divisions_enabled() -> bool:
    """Return whether the tally divisions toggle is currently switched ON."""
    return bool(get_tally_config().get('use_tally_divisions', False))

def get_hard_threshold(length: int) -> int:
    """Get the division threshold at or above which a word of given length is considered hard."""
    cfg = get_tally_config()
    thresholds = cfg.get('hard_thresholds', {})
    val = thresholds.get(str(length))
    if val is not None:
        try:
            return int(val)
        except (ValueError, TypeError):
            pass
    # Defaults:
    if length == 5:
        return 2  # Rare division of 2 (2nd division)
    if length == 6:
        return 2  # 2nd and 3rd divisions of 3
    return 3      # Rarest 3 divisions (3, 4, 5) for 7L+

def get_list_bonuses() -> dict:
    """Return configured extra points per mutually exclusive Word List (NWL, CSW_ONLY, AW)."""
    cfg = get_tally_config()
    bonuses = cfg.get('list_bonuses') or {}
    return {
        'NWL': max(0, int(bonuses.get('NWL', 0))),
        'CSW_ONLY': max(0, int(bonuses.get('CSW_ONLY', 1))),
        'AW': max(0, int(bonuses.get('AW', 2))),
    }

def get_list_bonus(list_key: str) -> int:
    """Return configured extra points for the given Word List key."""
    return get_list_bonuses().get(list_key, 0)

def get_word_division_info(word: str) -> dict:
    """
    Calculate per-Word-List division and point value for a specific word.
    Each Word List (NWL, CSW Only, AW) has its own isolated Division structure,
    plus an optional configurable Word List point bonus (default: +0 NWL, +1 CSW Only, +2 AW).
    """
    raw_word = str(word or '').strip().upper()
    length = len(raw_word)
    base_pts = get_base_points(length)
    max_pts = get_max_points(length)
    k_divisions = get_num_divisions(length)

    list_key = _get_word_list_key(raw_word)
    list_label = {'NWL': 'NWL', 'CSW_ONLY': 'CSW Only', 'AW': 'AW'}.get(list_key, 'NWL')
    list_bonus = get_list_bonus(list_key) if length >= 5 else 0

    stats = get_word_stats()
    find_count = stats.get(raw_word, 0)
    max_count = get_max_count_by_length(length, list_key=list_key)

    if length <= 4:
        # User requirement: "Do not apply this concept of divisions to 3 letter words and 4 letter words."
        # All 3- and 4-letter words are worth 1 point (no divisions or word-list bonus).
        total_pts = base_pts
        div_str = f"{total_pts} pt{'s' if total_pts != 1 else ''}"
        return {
            'word': raw_word,
            'length': length,
            'word_list': list_label,
            'list_key': list_key,
            'list_bonus': list_bonus,
            'div_points': base_pts,
            'count': find_count,
            'max_count': max_count,
            'has_divisions': False,
            'division': 1,
            'max_divisions': 1,
            'base_points': base_pts,
            'points': total_pts,
            'max_points': total_pts,
            'division_str': div_str
        }

    max_pts_for_list = max_pts + list_bonus

    # If no words of this length in this Word List have been found yet (max_count == 0):
    if max_count <= 0:
        total_pts = max_pts_for_list
        div_str = (
            f"{list_label} • Div {k_divisions}/{k_divisions} ({max_pts} + {list_bonus} {list_label} = {total_pts} pts)"
            if list_bonus > 0
            else f"{list_label} • Div {k_divisions}/{k_divisions} ({total_pts} of {max_pts_for_list} pts)"
        )
        return {
            'word': raw_word,
            'length': length,
            'word_list': list_label,
            'list_key': list_key,
            'list_bonus': list_bonus,
            'div_points': max_pts,
            'count': find_count,
            'max_count': 0,
            'has_divisions': True,
            'division': k_divisions,
            'max_divisions': k_divisions,
            'base_points': base_pts,
            'points': total_pts,
            'max_points': max_pts_for_list,
            'division_str': div_str
        }

    # Calculate division based on find count range within this Word List:
    # Division 1 = Most commonly found in this Word List
    # Division K = Rarest / unfound words in this Word List
    if find_count <= 0:
        division = k_divisions
    elif find_count >= max_count:
        division = 1
    else:
        frac = (max_count - find_count) / float(max_count)
        division = int(frac * k_divisions) + 1
        division = max(1, min(k_divisions, division))

    div_pts = base_pts + (division - 1)
    pts = div_pts + list_bonus
    div_str = (
        f"{list_label} • Div {division}/{k_divisions} ({div_pts} + {list_bonus} {list_label} = {pts} pts)"
        if list_bonus > 0
        else f"{list_label} • Div {division}/{k_divisions} ({pts} of {max_pts_for_list} pts)"
    )

    return {
        'word': raw_word,
        'length': length,
        'word_list': list_label,
        'list_key': list_key,
        'list_bonus': list_bonus,
        'div_points': div_pts,
        'count': find_count,
        'max_count': max_count,
        'has_divisions': True,
        'division': division,
        'max_divisions': k_divisions,
        'base_points': base_pts,
        'points': pts,
        'max_points': max_pts_for_list,
        'division_str': div_str
    }

def is_word_hard_by_tally(word: str) -> bool:
    """
    Determine whether a word is considered 'hard' based on its division in the tally file.
    Rule:
    - 3L and 4L: False (never counted as hard).
    - 10L+: All 10-letter words and greater are considered hard.
    - 5L to 9L: division >= hard_threshold (e.g. >= 2 for 5L, >= 2 for 6L, >= 3 for 7L/8L/9L).
    """
    raw_word = str(word or '').strip().upper()
    length = len(raw_word)
    if length <= 4:
        return False

    if length >= 10:
        # User requirement: All 10-letter words and greater are considered hard
        return True

    div_info = get_word_division_info(raw_word)
    thresh = get_hard_threshold(length)
    return div_info['division'] >= thresh

# Cached dictionary words by length for fast sampling:
# key -> (mtimes_tuple, by_len_lists, by_len_sets)
_DICT_WORDS_BY_LEN = {}

def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path) if path and os.path.exists(path) else 0.0
    except Exception:
        return 0.0

def _read_words_file(path: str) -> set:
    words = set()
    if path and os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    w = s.split()[0].upper()
                    if w and w.isalpha():
                        words.add(w)
        except Exception as e:
            print(f"[TallyDivisions] Error reading {path}: {e}")
    return words

def _load_dict_words_by_len(dict_name: str = 'ALL') -> dict:
    """Return (by_len_lists, by_len_sets) for lengths 5..9 in the requested dictionary, cached by file mtimes."""
    norm = (dict_name or 'ALL').strip()
    norm_lower = norm.lower()
    if norm_lower in ('all', 'all (full)', 'full'):
        key = 'ALL'
    elif norm_lower in ('nwl', 'nwl (us)'):
        key = 'NWL'
    elif norm_lower in ('csw', 'csw (intl)'):
        key = 'CSW'
    elif norm_lower in ('aw', 'added_words', 'added words'):
        key = 'added_words'
    elif norm_lower in ('csw_only', 'csw only'):
        key = 'csw_only'
    elif norm_lower in ('uniquenwl', 'nwl uniques', 'unique_nwl'):
        key = 'uniqueNWL'
    elif norm_lower in ('new_nwl', 'new nwl words'):
        key = 'new_nwl'
    elif norm_lower in ('new_csw', 'new csw words'):
        key = 'new_csw'
    elif norm_lower in ('new_added', 'new aw words'):
        key = 'new_added'
    elif norm_lower in ('all_new', 'all new words'):
        key = 'all_new'
    else:
        key = 'ALL'

    base_dir = os.path.dirname(os.path.abspath(__file__))
    dicts_dir = os.path.join(base_dir, 'dictionaries')
    aw_path = os.path.join(dicts_dir, 'added_words.txt')
    aw_dates_path = os.path.join(dicts_dir, 'added_words_dates.txt')
    csw_path = os.path.join(dicts_dir, 'CSW.txt')
    unique_nwl_path = os.path.join(dicts_dir, 'uniqueNWL.txt')
    new_nwl_path = os.path.join(dicts_dir, 'new_NWL.txt')
    new_csw_path = os.path.join(dicts_dir, 'new_CSW.txt')

    if key == 'NWL':
        dep_paths = (NWL_PATH,)
    elif key == 'CSW':
        dep_paths = (csw_path,)
    elif key == 'added_words':
        dep_paths = (aw_path,)
    elif key == 'csw_only':
        dep_paths = (csw_path, NWL_PATH)
    elif key == 'uniqueNWL':
        dep_paths = (unique_nwl_path,)
    elif key == 'new_nwl':
        dep_paths = (new_nwl_path,)
    elif key == 'new_csw':
        dep_paths = (new_csw_path,)
    elif key == 'new_added':
        dep_paths = (aw_dates_path, aw_path)
    elif key == 'all_new':
        dep_paths = (new_nwl_path, new_csw_path, aw_dates_path)
    else: # ALL
        dep_paths = (NWL_PATH, csw_path, aw_path)

    mtimes = tuple(_safe_mtime(p) for p in dep_paths)
    cached = _DICT_WORDS_BY_LEN.get(key)
    if cached and cached[0] == mtimes:
        return cached[1], cached[2]

    if key == 'NWL':
        word_set = _read_words_file(NWL_PATH)
    elif key == 'CSW':
        word_set = _read_words_file(csw_path)
    elif key == 'added_words':
        word_set = _read_words_file(aw_path)
    elif key == 'csw_only':
        word_set = _read_words_file(csw_path) - _read_words_file(NWL_PATH)
    elif key == 'uniqueNWL':
        word_set = _read_words_file(unique_nwl_path)
    elif key == 'new_nwl':
        word_set = _read_words_file(new_nwl_path)
    elif key == 'new_csw':
        word_set = _read_words_file(new_csw_path)
    elif key == 'new_added':
        word_set = _read_words_file(aw_dates_path) or _read_words_file(aw_path)
    elif key == 'all_new':
        word_set = _read_words_file(new_nwl_path) | _read_words_file(new_csw_path) | _read_words_file(aw_dates_path)
    else: # ALL
        word_set = _read_words_file(NWL_PATH) | _read_words_file(csw_path) | _read_words_file(aw_path)

    by_len_lists = {}
    by_len_sets = {}
    for w in word_set:
        l = len(w)
        if 5 <= l <= 9:
            by_len_lists.setdefault(l, []).append(w)
            by_len_sets.setdefault(l, set()).add(w)

    _DICT_WORDS_BY_LEN[key] = (mtimes, by_len_lists, by_len_sets)
    return by_len_lists, by_len_sets

def get_division_examples(dict_name: str = 'ALL') -> dict:
    """
    Fetch five examples of words from every division within 5, 6, 7, 8, and 9 letter words
    for the selected dictionary (default: ALL = NWL + CSW + AW), using each Word List's
    own isolated Division structure and configured Word List bonus points.
    """
    stats = get_word_stats()
    if not _STATS_LIST_INDEXED_READY and stats:
        _rebuild_stats_indices(stats)
    words_by_len, sets_by_len = _load_dict_words_by_len(dict_name)
    bonuses = get_list_bonuses()

    norm_lower = (dict_name or 'ALL').strip().lower()
    if norm_lower in ('nwl', 'nwl (us)', 'uniquenwl', 'nwl uniques', 'unique_nwl', 'new_nwl', 'new nwl words'):
        fixed_list_key = 'NWL'
    elif norm_lower in ('csw_only', 'csw only', 'new_csw', 'new csw words'):
        fixed_list_key = 'CSW_ONLY'
    elif norm_lower in ('aw', 'added_words', 'added words', 'new_added', 'new aw words'):
        fixed_list_key = 'AW'
    else:
        fixed_list_key = None

    wv = None
    if fixed_list_key is None:
        try:
            from word_validator import word_validator
            word_validator.ensure_csw_loaded()
            wv = word_validator
        except Exception:
            wv = None
    nwl_set = wv.nwl_words if wv else set()
    csw_set = wv.csw_words if wv else set()
    aw_set = wv.added_words if wv else set()

    def _fast_list_key(w):
        if fixed_list_key is not None:
            return fixed_list_key
        if w in nwl_set:
            return 'NWL'
        if w in csw_set:
            return 'CSW_ONLY'
        if w in aw_set:
            return 'AW'
        return 'NWL'

    result = {}

    for length in [5, 6, 7, 8, 9]:
        k_divs = get_num_divisions(length)
        base_pts = get_base_points(length)
        if fixed_list_key is not None:
            max_c = get_max_count_by_length(length, list_key=fixed_list_key)
            display_bonus = bonuses.get(fixed_list_key, 0)
        else:
            max_c = max(
                get_max_count_by_length(length, 'NWL'),
                get_max_count_by_length(length, 'CSW_ONLY'),
                get_max_count_by_length(length, 'AW'),
            )
            display_bonus = 0

        div_buckets = {d: [] for d in range(1, k_divs + 1)}
        words_seen = set()

        dict_list = words_by_len.get(length, [])
        dict_set = sets_by_len.get(length, set())
        all_words_count = len(dict_list)
        stats_words = [w for w in _STATS_BY_LEN.get(length, ()) if w in dict_set]
        div_counts = {d: 0 for d in range(1, k_divs + 1)}

        div_stats_buckets = {d: [] for d in range(1, k_divs + 1)}
        for w in stats_words:
            c_val = int(stats.get(w, 0))
            lk = _fast_list_key(w)
            lm = get_max_count_by_length(length, list_key=lk)
            if lm <= 0 or c_val <= 0:
                d_calc = k_divs
            elif c_val >= lm:
                d_calc = 1
            else:
                frac = (lm - c_val) / float(lm)
                d_calc = max(1, min(k_divs, int(frac * k_divs) + 1))
            div_counts[d_calc] += 1
            div_stats_buckets[d_calc].append((w, c_val, lk))
        div_counts[k_divs] += max(0, all_words_count - len(stats_words))

        for d in range(1, k_divs + 1):
            bucket = div_stats_buckets[d]
            if not bucket:
                continue
            chosen = bucket if len(bucket) <= 5 else random.sample(bucket, 5)
            for w, c_val, lk in chosen:
                pts = base_pts + (d - 1) + bonuses.get(lk, 0)
                div_buckets[d].append({
                    'word': w,
                    'count': c_val,
                    'points': pts,
                    'list_key': lk
                })
                words_seen.add(w)

        # 2. For any divisions not yet full (especially rare divisions with 0 finds), sample in O(1) directly from dict_list
        if all_words_count > 0 and any(len(div_buckets[d]) < 5 for d in range(1, k_divs + 1)):
            tries = min(all_words_count * 2, 1500)
            for _ in range(tries):
                w = dict_list[random.randrange(all_words_count)]
                if w in words_seen:
                    continue
                c_val = int(stats.get(w, 0))
                lk = _fast_list_key(w)
                lm = get_max_count_by_length(length, list_key=lk)
                if lm <= 0 or c_val <= 0:
                    d = k_divs
                elif c_val >= lm:
                    d = 1
                else:
                    frac = (lm - c_val) / float(lm)
                    d = max(1, min(k_divs, int(frac * k_divs) + 1))
                if len(div_buckets[d]) < 5:
                    div_buckets[d].append({
                        'word': w,
                        'count': c_val,
                        'points': base_pts + (d - 1) + bonuses.get(lk, 0),
                        'list_key': lk
                    })
                    words_seen.add(w)
                    if all(len(div_buckets[dd]) >= 5 for dd in range(1, k_divs + 1)):
                        break

        divisions_data = {}
        active_list_maxes = (
            [max_c] if fixed_list_key is not None
            else [
                m for m in (
                    get_max_count_by_length(length, 'NWL'),
                    get_max_count_by_length(length, 'CSW_ONLY'),
                    get_max_count_by_length(length, 'AW'),
                ) if m > 0
            ]
        )
        for d in range(1, k_divs + 1):
            pts = base_pts + (d - 1) + display_bonus
            if active_list_maxes:
                lows = []
                highs = []
                for lm_val in active_list_maxes:
                    if d == 1:
                        lows.append(max(1, int(lm_val * (k_divs - 1) / float(k_divs))))
                        highs.append(lm_val)
                    elif d == k_divs:
                        lows.append(0)
                        highs.append(int(lm_val / float(k_divs)))
                    else:
                        lows.append(int(lm_val * (k_divs - d) / float(k_divs)))
                        highs.append(int(lm_val * (k_divs - d + 1) / float(k_divs)))
                low = min(lows)
                high = max(highs)
                rng_str = f"{low} find{'s' if low != 1 else ''}" if low == high else f"{low} – {high} finds"
            else:
                rng_str = "0 finds (default: maximum division)" if d == k_divs else "—"

            divisions_data[str(d)] = {
                'division': d,
                'points': pts,
                'range_str': rng_str,
                'word_count': div_counts.get(d, 0),
                'words': div_buckets[d]
            }

        result[str(length)] = {
            'length': length,
            'max_divisions': k_divs,
            'base_points': base_pts,
            'max_count': max_c,
            'list_bonus': display_bonus,
            'threshold': get_hard_threshold(length),
            'divisions': divisions_data
        }

    return result

def is_wotd_eligible(word: str) -> bool:
    """
    Check if a candidate word is eligible for Word of the Day.
    Rule:
    - 6-letter words: Only allow the rarest division (Division 3).
    - 7-letter words or greater: Only allow the 3 rarest divisions (Divisions 3, 4, 5).
    - If divisions for the letter length have not been made yet, default to anything (eligible).
    """
    raw_word = str(word or '').strip().upper()
    length = len(raw_word)
    if not (6 <= length <= 10):
        return False

    max_c = get_max_count_by_length(length)
    k_divs = get_num_divisions(length)
    if max_c < k_divs:
        # Divisions have not been made/established yet for this letter length: default to anything
        return True

    div_info = get_word_division_info(raw_word)
    div = div_info['division']

    if length == 6:
        # "as well as the rarest division for 6-letter words for candidates of the Word of the Day"
        return div == k_divs

    # "only allow the 3 rarest divisions (for 7-letter words or greater)"
    # For K=5 divisions, rarest 3 are 3, 4, 5 (or div >= k_divs - 2)
    return div >= max(1, k_divs - 2)
