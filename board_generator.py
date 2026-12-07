"""
Board Generator for Morpheme Boggle Game
Generates boards with bonus word embedding and validation

ARCHITECTURAL PREFACE MANDATE (DO NOT VIOLATE):
1. All board generation and Spinner Set rules/logic must be applied identically across
   Standard Game Rooms, Solo, With Friends (Private Matches), and Tournaments
   (excluding Multiplayer Subanagrams).
2. The Spinner Set declared at 0:45 during intermission is an ironclad contract:
   parameters must NEVER mutate at 0:00 or mid-round, and the generated board must
   strictly abide by the declared Spinner Set parameters.
"""

import random
import time
import os
import sqlite3
import json
import threading
from word_validator import word_validator, use_added_words_ctx
from db import get_db, get_db_connection, DB_PATH

DEBUG_FLOW_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'debug_flow.log')

# Default letter weights export
LETTER_WEIGHTS = [1] * 26

# Letter frequency (A-Z)
# Medium/Hard weights - CUSTOMIZED: Peak Connectivity for 7-10L words
# User-provided frequencies for 4x4 (A-Z)
LETTER_FREQ_USER = [
    50,  # A
    95,  # B
    200, # C
    136, # D
    400, # E
    150, # F
    120, # G
    180, # H
    700, # I
    1,   # J (Drastic Reduction)
    2,   # K (Drastic Reduction)
    247, # L
    180, # M
    225, # N
    268, # O
    160, # P
    1,   # Q (Drastic Reduction)
    279, # R
    269, # S
    240, # T
    157, # U
    20,  # V (Reduced)
    20,  # W (Reduced)
    1,   # X (Drastic Reduction)
    95,  # Y
    1,   # Z (Drastic Reduction)
]

# Easy weights (Sum = 10000) - CUSTOMIZED: Peak Density
LETTER_FREQ_EASY = [
    200, # A
    230,  # B
    650,  # C (Boosted per user request)
    410,  # D
    1400, # E
    450,  # F (Boosted per request)
    300,  # G
    550,  # H (Boosted per request)
    1400, # I
    1,    # J (Hardened)
    2,    # K (Hardened)
    560,  # L
    580,  # M (Boosted per user request)
    580,  # N
    610,  # O
    590,  # P (Boosted per user request)
    1,    # Q (Hardened)
    730,  # R
    940,  # S
    570,  # T
    600,  # U
    50,   # V
    60,   # W
    2,    # X (Hardened)
    180,  # Y
    1,    # Z (Hardened)
]

LETTER_FREQ_EQUALITY = [
    700, 413, 413, 413, 700, 413, 413, 413, 700, 25, 413, 413, 413, 413, 700, 413, 25, 413, 413, 413, 700, 413, 413, 25, 413, 25
]

LETTER_FREQ_SUPER_DENSITY = [
    250, # A
    150,  # B
    350,  # C
    300,  # D
    1600, # E
    250,  # F
    150,  # G
    300,  # H
    1500, # I
    1,    # J (Near Zero)
    2,    # K (Near Zero)
    500,  # L
    350,  # M
    600,  # N
    1000, # O
    250,  # P
    1,    # Q (Near Zero)
    600,  # R
    800,  # S
    800,  # T
    400,  # U
    10,   # V (Reduced)
    15,   # W (Reduced)
    1,    # X (Near Zero)
    100,  # Y
    1,    # Z (Near Zero)
]

VOWELS = "AEIOU"
CONSONANTS = "BCDFGHJKLMNPQRSTVWXYZ"
# User-identified difficult letters for Hard rounds (with common support for density)
RARE_SET = "ZXQJKVWYPFBHCMAU" + "ETAOINSRHDLU" + "AEIOUAEIOU"  # Blend with common consonants and 10 vowels

# Sparse weights for large grids with low word count targets (Reduced common vowels/consonants)
# Sparse weights for large grids with low word count targets (Heavily reduced vowels/common consonants)
# Sum = 2605 (approx 1/4 of standard 10000 set for rare packing)
LETTER_FREQ_SPARSE = [
    180,  # A (Increased)
    120,  # B
    360,  # C (Boosted per user request)
    110,  # D
    140,  # E
    320,  # F (Boosted per user request)
    120,  # G
    320,  # H (Boosted per user request)
    140,  # I (Increased)
    5,    # J (Hardened)
    40,   # K (Decreased)
    140,  # L
    340,  # M (Boosted per user request)
    110,  # N
    140,  # O (Increased)
    320,  # P (Boosted per user request)
    1,    # Q (Hardened)
    730,  # R
    940,  # S
    570,  # T
    600,  # U
    20,   # V (Reduced)
    30,   # W (Reduced)
    2,    # X (Hardened)
    180,  # Y
    1,    # Z (Hardened)
]

# Pre-generated board cache state
ACTIVE_REFILLS = set()
ACTIVE_REFILLS_LOCK = threading.Lock()
_BOARD_GEN_SERIAL_LOCK = threading.Lock()
_BOARD_GEN_TLS = threading.local()

# Bump this version whenever the solver logic changes in a way that affects
# board word lists (e.g. AW inclusion, trie changes). This automatically
# invalidates all pre-generated cached boards so stale ones are never served.
BOARD_CACHE_VERSION = 14


def _normalize_difficulty_base(difficulty):
    """Strip '(XX%)' suffix and normalize to 'Easy', 'Medium', or 'Hard'."""
    raw = str(difficulty or 'Medium').split('(')[0].strip()
    low = raw.lower()
    if 'easy' in low or 'beginner' in low:
        return 'Easy'
    if 'hard' in low or 'expert' in low or 'difficult' in low:
        return 'Hard'
    return 'Medium'


def _is_bonus_letter_format(board_format):
    fmt = str(board_format or '').strip().lower()
    return ('bonus letter' in fmt) or (fmt == 'bonus')


def _sanitize_special_tiles_for_format(board, board_format, bonus_cell):
    """Ensure bonus_cell ONLY exists on Bonus Letter format and '/' ONLY exists on Either/Or format."""
    fmt_low = str(board_format or 'Normal').strip().lower()
    is_bl = _is_bonus_letter_format(fmt_low)
    is_eo = ('either' in fmt_low)

    # Mutual exclusivity: Bonus Letter cannot have Either/Or tiles; Either/Or cannot have bonus_cell
    if not is_bl:
        bonus_cell = None

    if is_eo:
        bonus_cell = None
        # Ensure at least one dual tile exists
        if isinstance(board, list) and len(board) > 0:
            is_3d = isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
            has_dual = False
            if is_3d:
                has_dual = any('/' in str(board[f][r][c]) for f in range(len(board)) for r in range(len(board[f])) for c in range(len(board[f][r])))
                if not has_dual and len(board) > 0 and len(board[0]) > 0 and len(board[0][0]) > 0:
                    board[0][0][0] = f"{board[0][0][0]}/E" if '/' not in str(board[0][0][0]) else board[0][0][0]
            else:
                has_dual = any('/' in str(board[r][c]) for r in range(len(board)) for c in range(len(board[r])))
                if not has_dual and len(board) > 0 and len(board[0]) > 0:
                    board[0][0] = f"{board[0][0]}/E" if '/' not in str(board[0][0]) else board[0][0]
    else:
        # Non-Either/Or formats MUST NEVER contain '/'
        if isinstance(board, list) and len(board) > 0:
            is_3d = isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
            if is_3d:
                for f in range(len(board)):
                    for r in range(len(board[f])):
                        for c in range(len(board[f][r])):
                            val = str(board[f][r][c])
                            if '/' in val:
                                board[f][r][c] = val.split('/')[0] or 'E'
            else:
                for r in range(len(board)):
                    for c in range(len(board[r])):
                        val = str(board[r][c])
                        if '/' in val:
                            board[r][c] = val.split('/')[0] or 'E'
    return bonus_cell


def is_board_count_valid(word_count, target_range):
    """Ensure actual word_count falls strictly within the spun target_range (e.g. 100-199 for 100-200, 300-399 for 300-400)."""
    if not target_range:
        return True
    try:
        if isinstance(target_range, (list, tuple)) and len(target_range) >= 2:
            r_min = int(target_range[0])
            r_max = int(target_range[1]) - 1
            return (r_min <= word_count <= r_max)
            
        s_range = str(target_range).replace(',', '-').strip()
        if '-' in s_range:
            parts = s_range.split('-')
            if len(parts) == 2:
                r_min = int(parts[0])
                r_max = int(parts[1]) - 1
                return (r_min <= word_count <= r_max)
        elif '+' in s_range:
            r_min = int(s_range.replace('+', '').strip())
            return (word_count >= r_min)
    except Exception as e:
        print(f"[is_board_count_valid] Error parsing target_range '{target_range}': {e}")
        return False
    return False

def serialize_param_key(dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length, difficulty, use_added_words=False):
    d_upper = str(dictionary).upper()
    if "+ AW" in d_upper or "+AW" in d_upper or "ADDED" in d_upper:
        use_added_words = True
        normalized_dict = d_upper.replace("+ AW", "").replace("+AW", "").replace("ADDED", "").strip()
        if normalized_dict not in ["NWL", "CSW"]:
            normalized_dict = "NWL"
    else:
        normalized_dict = d_upper if d_upper in ["NWL", "CSW"] else dictionary

    norm_diff = _normalize_difficulty_base(difficulty)

    return json.dumps({
        "v": BOARD_CACHE_VERSION,
        "dimensions": dimensions,
        "bonus_word_len": len(bonus_word) if isinstance(bonus_word, str) else (bonus_word if isinstance(bonus_word, int) else 0),
        "word_count_range": list(word_count_range) if isinstance(word_count_range, (list, tuple)) else word_count_range,
        "dictionary": normalized_dict,
        "board_format": board_format,
        "min_word_length": min_word_length,
        "difficulty": norm_diff,
        "use_added_words": bool(use_added_words)
    }, sort_keys=True)

def get_board_hash(board):
    if not board:
        return ""
    # Detect if 3D
    is_3d = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
    if is_3d:
        chars = []
        for plane in board:
            for row in plane:
                for cell in row:
                    chars.append(str(cell))
        return "".join(chars).upper()
    else:
        chars = []
        for row in board:
            for cell in row:
                chars.append(str(cell))
        return "".join(chars).upper()

def is_board_hash_used(board_hash, conn=None):
    if not board_hash:
        return False
    try:
        if conn is not None:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM used_boards WHERE board_hash = ? LIMIT 1;", (board_hash,))
            row = cursor.fetchone()
            return row is not None
        else:
            with get_db() as c:
                cursor = c.cursor()
                cursor.execute("SELECT 1 FROM used_boards WHERE board_hash = ? LIMIT 1;", (board_hash,))
                row = cursor.fetchone()
                return row is not None
    except Exception as e:
        print(f"[BoardGen] Error checking used board hash: {e}")
        return False

def mark_board_hash_used(board_hash, conn=None):
    if not board_hash:
        return False
    try:
        if conn is not None:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO used_boards (board_hash, used_at) VALUES (?, ?);", (board_hash, time.time()))
            conn.commit()
            return True
        else:
            with get_db() as c:
                cursor = c.cursor()
                cursor.execute("INSERT INTO used_boards (board_hash, used_at) VALUES (?, ?);", (board_hash, time.time()))
                c.commit()
                return True
    except sqlite3.IntegrityError:
        # Already inserted by another thread/process (true duplicate)
        return False
    except Exception as e:
        print(f"[BoardGen] Error marking board hash as used (database locked/error): {e}")
        # Database lock or other system errors should NOT trigger infinite regeneration loop!
        # Return True so the generator accepts the board and moves on.
        return True


def pop_any_cached_board(dimensions, min_word_length=3, target_format=None, exclude_format=None, dictionary=None, use_added_words=None, word_count_range=None, difficulty=None, allow_format_relaxation=False, allow_any_min_len=False, strict_wc=False):
    if isinstance(dimensions, (tuple, list)):
        if len(dimensions) == 3:
            dimensions = f"{dimensions[0]}x{dimensions[1]}x{dimensions[2]}"
        else:
            dimensions = f"{dimensions[0]}x{dimensions[1]}"
    elif dimensions:
        dimensions = str(dimensions)

    floor_len = 4 if '4x6' in dimensions else (5 if '5x7' in dimensions else (6 if ('6x8' in dimensions or '3x3x3' in dimensions) else 3))
    min_word_length = max(floor_len, int(min_word_length or floor_len))

    # Normalize dictionary and use_added_words if provided
    norm_dict = None
    is_aw = None
    if dictionary is not None:
        d_up = str(dictionary).upper()
        norm_dict = 'CSW' if 'CSW' in d_up else 'NWL'
        if '+ AW' in d_up or '+AW' in d_up or d_up in ['AW', 'ADDED_WORDS']:
            is_aw = True
    if use_added_words is not None:
        is_aw = bool(use_added_words or is_aw)

    norm_diff = _normalize_difficulty_base(difficulty) if (difficulty and str(difficulty).lower() != 'random') else None

    conn = None
    try:
        conn = get_db_connection(timeout=60.0, row_factory=sqlite3.Row)
        cursor = conn.cursor()
        
        seen_ids = []
        # Multi-stage relaxation:
        # Tier 0: exact match (format, min_len, dict, aw, word_count_range, difficulty)
        # Tier 1: relax word_count_range
        # Tier 2: relax target_format (only if allow_format_relaxation=True)
        # Tier 3: relax dictionary & aw while STRICTLY preserving min_word_length
        # Tier 4: allow ANY valid board for this dimension with matching min_word_length
        for tier in range(5):
            attempts = 0
            while attempts < 8:
                attempts += 1
                where_clauses = ["param_key LIKE ?"]
                query_params = [f'%"dimensions": "{dimensions}"%']

                # Minimum word length filter: preserve min_word_length unless allow_any_min_len
                if min_word_length is not None and not allow_any_min_len:
                    where_clauses.append("param_key LIKE ?")
                    query_params.append(f'%"min_word_length": {int(min_word_length)},%')

                if word_count_range and (tier < 4 or strict_wc):
                    where_clauses.append("param_key LIKE ?")
                    query_params.append(f'%"word_count_range": "{word_count_range}"%')

                if seen_ids:
                    where_clauses.append(f"id NOT IN ({','.join('?' * len(seen_ids))})")
                    query_params.extend(seen_ids)

                if tier < 4 and norm_dict:
                    where_clauses.append("param_key LIKE ?")
                    query_params.append(f'%"dictionary": "{norm_dict}"%')

                if tier < 4:
                    if is_aw is True:
                        where_clauses.append("param_key LIKE ?")
                        query_params.append('%"use_added_words": true%')
                    elif is_aw is False:
                        where_clauses.append("param_key LIKE ?")
                        query_params.append('%"use_added_words": false%')

                if norm_diff:
                    where_clauses.append("param_key LIKE ?")
                    query_params.append(f'%"difficulty": "{norm_diff}"%')

                fmt_idx = None
                if target_format and (tier < 2 or not allow_format_relaxation):
                    where_clauses.append("param_key LIKE ?")
                    fmt_idx = len(query_params)
                    query_params.append(f'%"board_format": "{target_format}"%')
                elif exclude_format:
                    where_clauses.append("param_key NOT LIKE ?")
                    query_params.append(f'%"board_format": "%{exclude_format}%"%')

                where_sql = " AND ".join(where_clauses)
                cursor.execute(f"SELECT id, param_key, board_json FROM pregenerated_boards WHERE {where_sql} ORDER BY RANDOM() LIMIT 1;", tuple(query_params))
                row = cursor.fetchone()

                if not row and target_format and (tier < 2 or not allow_format_relaxation) and fmt_idx is not None:
                    # Try wildcard format match
                    query_params[fmt_idx] = f'%"board_format": "%{target_format}%"%'
                    cursor.execute(f"SELECT id, param_key, board_json FROM pregenerated_boards WHERE {where_sql} ORDER BY RANDOM() LIMIT 1;", tuple(query_params))
                    row = cursor.fetchone()

                if not row:
                    break  # advance to next relaxation tier

                seen_ids.append(row['id'])

                param_key_str = row['param_key']
                try:
                    params = json.loads(param_key_str)
                except Exception as e:
                    print(f"[BoardGen] Error parsing param_key JSON: {e}")
                    params = {}
                if params.get('v') != BOARD_CACHE_VERSION:
                    cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row['id'],))
                    conn.commit()
                    continue

                # In tier 4, adapt dictionary & aw to the board's own attributes
                board_norm_dict = norm_dict
                board_is_aw = is_aw
                if tier >= 4:
                    board_norm_dict = str(params.get('dictionary', 'NWL')).upper().replace('+ AW', '').replace('+AW', '').strip()
                    if board_norm_dict not in ['NWL', 'CSW']: board_norm_dict = 'NWL'
                    board_is_aw = bool(params.get('use_added_words', False))

                # Strict validation against requested dictionary and use_added_words in earlier tiers
                if tier < 4 and norm_dict:
                    cached_d = str(params.get('dictionary', 'NWL')).upper().replace('+ AW', '').replace('+AW', '').strip()
                    if cached_d not in ['NWL', 'CSW']: cached_d = 'NWL'
                    if cached_d != norm_dict:
                        continue
                if tier < 4 and is_aw is not None:
                    cached_aw = bool(params.get('use_added_words', False))
                    if cached_aw != is_aw:
                        continue

                board_json = row['board_json']
                try:
                    data = json.loads(board_json)
                    board = data["board"]
                    all_words = data.get("all_words") or data.get("words") or list((data.get("all_words_dict") or {}).keys())
                    if not board or not all_words:
                        continue
                except Exception as row_err:
                    print(f"[BoardGen] Skipping malformed cached board row {row['id']}: {row_err}")
                    continue
                
                if tier >= 3:
                    min_l_int = int(params.get('min_word_length', min_word_length or 3))
                else:
                    min_l_int = int(min_word_length or 3)
                playable_words = [w for w in all_words if len(w) >= min_l_int]
                if board_norm_dict != 'CSW':
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            word_validator.word_validator.ensure_csw_loaded()
                            playable_words = [w for w in playable_words if not word_validator.word_validator.is_csw_only(w)]
                    except Exception:
                        pass
                else:
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            word_validator.word_validator.ensure_csw_loaded()
                            csw_only_cnt = sum(1 for w in playable_words if word_validator.word_validator.is_csw_only(w))
                            if csw_only_cnt == 0:
                                print(f"[BoardGen] Discarding any_cached board for {dimensions}: 0 CSW-only words on board for CSW dictionary")
                                continue
                    except Exception:
                        pass

                if board_is_aw is True:
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            aw_cnt = sum(1 for w in playable_words if word_validator.word_validator.is_added_word(w))
                            if aw_cnt == 0:
                                print(f"[BoardGen] Discarding any_cached board for {dimensions}: 0 Added Words on board for +AW dictionary")
                                continue
                    except Exception:
                        pass

                actual_count = len(playable_words)

                # For + AW, word count must strictly be >= 300
                if board_is_aw is True and actual_count < 300:
                    print(f"[BoardGen] Discarding any_cached board for {dimensions}: +AW requires >= 300 words, got {actual_count}")
                    continue

                # Standard NWL/CSW must never serve 400-499 words (400-500 is +AW only) or < 50 words
                if not board_is_aw and (actual_count < 50 or 400 <= actual_count <= 499):
                    print(f"[BoardGen] Discarding any_cached board for {dimensions}: non-AW count {actual_count} invalid for NWL/CSW buckets")
                    continue

                if (tier < 4 or strict_wc) and word_count_range and not is_board_count_valid(actual_count, word_count_range):
                    print(f"[BoardGen] Discarding any_cached board for {dimensions}: actual count {actual_count} outside requested range {word_count_range}")
                    continue

                matching_min_words = sum(1 for w in playable_words if len(w) == min_l_int)
                min_req_count = 3 if tier < 3 else 1
                if matching_min_words < min_req_count:
                    print(f"[BoardGen] Discarding any_cached board for {dimensions}: only {matching_min_words} words of length {min_l_int} (needed >= {min_req_count})")
                    continue

                board_hash = get_board_hash(board)
                if not mark_board_hash_used(board_hash, conn=conn):
                    print(f"[BoardGen] Discarding cached board (layout already used globally: {board_hash})")
                    cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row['id'],))
                    conn.commit()
                    continue
                    
                bonus_cell = tuple(data["bonus_cell"]) if data.get("bonus_cell") else None
                board_format_ret = data.get("board_format_ret", data.get("board_format", target_format or "Normal"))
                if not cached_mania_board_is_valid(board, board_format_ret):
                    print(f"[BoardGen] Discarding any_cached board: format '{board_format_ret}' lacks its required letter abundance")
                    continue
                if target_format and not allow_format_relaxation:
                    if str(board_format_ret).strip().lower() != str(target_format).strip().lower():
                        continue
                _is_3d_b = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
                _has_split = any(
                    '/' in str(c)
                    for r in (board if not _is_3d_b else [row for face in board for row in face])
                    for c in (r if isinstance(r, list) else [r])
                ) if isinstance(board, list) else False
                if _has_split and (not target_format or 'either' not in str(target_format).lower()):
                    continue
                if target_format and 'either' in str(target_format).lower() and not _has_split:
                    continue
                if _has_split:
                    board_format_ret = 'Either/Or'
                bonus_cell = _sanitize_special_tiles_for_format(board, board_format_ret, bonus_cell)
                
                all_words_dict = {}
                for w, path in data["all_words_dict"].items():
                    all_words_dict[w] = [tuple(coord) for coord in path]
                    
                ratio = data.get("ratio", data.get("uniqueness_ratio", 0.0))
                if norm_diff:
                    try:
                        dims_p = str(dimensions).lower().split('x')
                        d_cnt = int(dims_p[0]) if len(dims_p) == 3 else 1
                        r_cnt = int(dims_p[1] if len(dims_p) == 3 else dims_p[0]) if len(dims_p) >= 2 else 4
                        c_cnt = int(dims_p[2] if len(dims_p) == 3 else dims_p[1]) if len(dims_p) >= 2 else 4
                        achieved_cached_diff = BoardGenerator().get_difficulty_label(ratio, r_cnt, c_cnt, board_norm_dict or 'NWL', depth=d_cnt, min_word_length=min_l_int)
                        if _normalize_difficulty_base(achieved_cached_diff) != norm_diff:
                            print(f"[BoardGen] Discarding any_cached board for {dimensions}: ratio {ratio:.3f} is '{achieved_cached_diff}', expected '{norm_diff}'")
                            continue
                    except Exception as _diff_chk_err:
                        print(f"[BoardGen] Warning checking cached difficulty in any_cached: {_diff_chk_err}")

                dims_p = str(dimensions).lower().split('x')
                d_cnt = int(dims_p[0]) if len(dims_p) == 3 else 1
                if difficulty and _normalize_difficulty_base(difficulty) in ["Medium", "Hard"]:
                    if BoardGenerator()._has_ing_sequence(board, d_cnt):
                        print(f"[BoardGen] Discarding any_cached board for {dimensions}: has forbidden 'ING' sequence on {difficulty}")
                        cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row['id'],))
                        conn.commit()
                        continue

                final_bonus_word = data.get("final_bonus_word", data.get("bonus_word", ""))
                
                # Consume ONLY the board we are actually serving (mismatched boards stay in the pool)
                cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row['id'],))
                conn.commit()
                if cursor.rowcount == 0:
                    continue  # another thread already took this board
                return (board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word, params)
    except Exception as e:
        print(f"[BoardGen] Error in pop_any_cached_board: {e}")
    finally:
        if conn:
            try: conn.close()
            except: pass
    return None


def pop_random_cached_board_balanced(dimensions, exclude_word_count_range=None):
    """Pop a random cached board while balancing across available word_count_range buckets
    and avoiding repeating exclude_word_count_range back-to-back."""
    if isinstance(dimensions, (tuple, list)):
        if len(dimensions) == 3:
            dimensions = f"{dimensions[0]}x{dimensions[1]}x{dimensions[2]}"
        else:
            dimensions = f"{dimensions[0]}x{dimensions[1]}"
    elif dimensions:
        dimensions = str(dimensions)

    buckets = ['50-100', '100-200', '200-300', '300-400', '400-500', '500+']
    available = []
    conn = None
    try:
        conn = get_db_connection(timeout=30.0)
        cursor = conn.cursor()
        dim_pat = f'%"dimensions": "{dimensions}"%'
        for wc in buckets:
            cursor.execute(
                "SELECT 1 FROM pregenerated_boards WHERE param_key LIKE ? AND param_key LIKE ? LIMIT 1;",
                (dim_pat, f'%"word_count_range": "{wc}"%')
            )
            if cursor.fetchone():
                available.append(wc)
    except Exception as e:
        print(f"[BoardGen] Error scanning buckets in pop_random_cached_board_balanced: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass

    if available:
        excl = str(exclude_word_count_range or '').strip()
        non_excluded = [wc for wc in available if wc != excl]
        candidates = non_excluded if non_excluded else available
        random.SystemRandom().shuffle(candidates)
        for cand_wc in candidates:
            res = pop_any_cached_board(
                dimensions,
                word_count_range=cand_wc,
                allow_format_relaxation=True,
                allow_any_min_len=True,
                strict_wc=True,
            )
            if res:
                return res

    return pop_any_cached_board(
        dimensions,
        allow_format_relaxation=True,
        allow_any_min_len=True,
    )

def cached_mania_board_is_valid(board, board_format):
    """A '<L> Mania' board must really contain its letter in the required abundance
    (20% for uncommon letters, 33% otherwise). Non-Mania formats always pass."""
    try:
        parts = str(board_format or '').split()
        if len(parts) != 2 or parts[1].lower() != 'mania':
            return str(board_format or '').strip().lower() != 'mania'
        letter = parts[0].upper()
        if len(letter) != 1 or not letter.isalpha():
            return False
        flat = []
        def _walk(x):
            if isinstance(x, (list, tuple)):
                for y in x: _walk(y)
            else:
                flat.append(str(x).upper())
        _walk(board)
        cells = [c for c in flat if c.strip()]
        if not cells:
            return False
        ratio = 0.20 if letter in {'Q', 'Z', 'J', 'X', 'K'} else 0.33
        need = max(2, round(len(cells) * ratio))
        return sum(1 for c in cells if c == letter) >= need
    except Exception:
        return False

def pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len=None, word_count_range=None, difficulty=None):
    if isinstance(dimensions, (tuple, list)):
        if len(dimensions) == 3:
            dimensions = f"{dimensions[0]}x{dimensions[1]}x{dimensions[2]}"
        else:
            dimensions = f"{dimensions[0]}x{dimensions[1]}"
    elif dimensions:
        dimensions = str(dimensions)

    floor_len = 4 if '4x6' in dimensions else (5 if '5x7' in dimensions else (6 if ('6x8' in dimensions or '3x3x3' in dimensions) else 3))
    min_word_length = max(floor_len, int(min_word_length or floor_len))
    """
    Find and pop a board from pregenerated_boards that strictly matches:
    - dimensions
    - normalized dictionary (NWL vs CSW)
    - board_format
    - min_word_length
    - use_added_words (Added Words toggle)
    - bonus_word_len (if provided)
    - word_count_range (if provided)
    """
    conn = None
    try:
        conn = get_db_connection(timeout=60.0, row_factory=sqlite3.Row)
        cursor = conn.cursor()
        
        where_parts = []
        sql_params = []
        if dimensions:
            where_parts.append('param_key LIKE ?')
            sql_params.append(f'%"dimensions": "{dimensions}"%')
        if board_format and str(board_format).lower() != 'normal':
            where_parts.append('param_key LIKE ?')
            sql_params.append(f'%"board_format": "{board_format}"%')
        norm_diff = _normalize_difficulty_base(difficulty) if difficulty else None
        if norm_diff:
            where_parts.append('param_key LIKE ?')
            sql_params.append(f'%"difficulty": "{norm_diff}"%')
            
        where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
        query = f"SELECT id, param_key FROM pregenerated_boards {where_sql} ORDER BY id DESC LIMIT 500;"
        cursor.execute(query, tuple(sql_params))
        rows = cursor.fetchall()
        
        d_target = str(dictionary).upper().replace("+ AW", "").replace("+AW", "").replace("ADDED", "").strip()
        if d_target not in ["NWL", "CSW"]:
            d_target = "NWL"
            
        matched_row = None
        for row in rows:
            try:
                params = json.loads(row['param_key'])
            except:
                continue
            if params.get('v') != BOARD_CACHE_VERSION: continue
            if params.get('dimensions') != dimensions: continue
            d_param = str(params.get('dictionary', 'NWL')).upper().replace("+ AW", "").replace("+AW", "").replace("ADDED", "").strip()
            if d_param not in ["NWL", "CSW"]: d_param = "NWL"
            if d_param != d_target: continue
            if bool(params.get('use_added_words', False)) != bool(use_added_words): continue
            if bool(use_added_words) and str(params.get('word_count_range', '')) in ['50-100', '100-200', '200-300']: continue
            if str(params.get('board_format')).upper().strip() != str(board_format).upper().strip(): continue
            if int(params.get('min_word_length', 3)) != int(min_word_length): continue
            if word_count_range and str(params.get('word_count_range', '')).strip() != str(word_count_range).strip(): continue
            cached_bw_l = int(params.get('bonus_word_len', 0) or 0)
            if bonus_word_len and cached_bw_l != int(bonus_word_len): continue
            if difficulty and _normalize_difficulty_base(params.get('difficulty')) != _normalize_difficulty_base(difficulty): continue
            matched_row = row
            break
            
        if matched_row:
            cursor.execute("SELECT board_json FROM pregenerated_boards WHERE id = ?;", (matched_row['id'],))
            check_row = cursor.fetchone()
            if check_row:
                cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (matched_row['id'],))
                conn.commit()
                
                data = json.loads(check_row['board_json'])
                board = data["board"]
                
                board_hash = get_board_hash(board)
                if not mark_board_hash_used(board_hash, conn=conn):
                    print(f"[BoardGen] Discarding compatible cached board (layout already used: {board_hash})")
                    try: conn.close()
                    except: pass
                    conn = None
                    return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)

                all_words = data.get("all_words") or data.get("words") or list((data.get("all_words_dict") or {}).keys())
                min_l_int = int(min_word_length)
                playable_words = [w for w in all_words if len(w) >= min_l_int]
                if d_target != "CSW":
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            word_validator.word_validator.ensure_csw_loaded()
                            playable_words = [w for w in playable_words if not word_validator.word_validator.is_csw_only(w)]
                    except Exception:
                        pass
                else:
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            word_validator.word_validator.ensure_csw_loaded()
                            csw_only_cnt = sum(1 for w in playable_words if word_validator.word_validator.is_csw_only(w))
                            if csw_only_cnt == 0:
                                print(f"[BoardGen] Discarding compatible cached board for {dimensions}: 0 CSW-only words on board for CSW dictionary")
                                try: conn.close()
                                except: pass
                                conn = None
                                return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                    except Exception:
                        pass

                if bool(use_added_words):
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            aw_cnt = sum(1 for w in playable_words if word_validator.word_validator.is_added_word(w))
                            if aw_cnt == 0:
                                print(f"[BoardGen] Discarding compatible cached board for {dimensions}: 0 Added Words on board for +AW dictionary")
                                try: conn.close()
                                except: pass
                                conn = None
                                return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                    except Exception:
                        pass

                actual_count = len(playable_words)

                if bool(use_added_words) and actual_count < 300:
                    print(f"[BoardGen] Discarding compatible cached board for use_added_words: only {actual_count} playable words (< 300 required)")
                    try: conn.close()
                    except: pass
                    conn = None
                    return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)

                if word_count_range and not is_board_count_valid(actual_count, word_count_range):
                    print(f"[BoardGen] Discarding compatible cached board: actual count {actual_count} outside requested range {word_count_range}")
                    try: conn.close()
                    except: pass
                    conn = None
                    return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)

                matching_min_words = sum(1 for w in playable_words if len(w) == min_l_int)
                if matching_min_words < 3:
                    print(f"[BoardGen] Discarding compatible cached board for {dimensions}: only {matching_min_words} words of length {min_l_int} (needed >= 3)")
                    try: conn.close()
                    except: pass
                    conn = None
                    return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                bonus_cell = tuple(data["bonus_cell"]) if data.get("bonus_cell") else None
                board_format_ret = data.get("board_format_ret", board_format)
                if not cached_mania_board_is_valid(board, board_format_ret):
                    print(f"[BoardGen] Discarding compatible cached board: format '{board_format_ret}' lacks its required letter abundance")
                    try: conn.close()
                    except: pass
                    conn = None
                    return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                bonus_cell = _sanitize_special_tiles_for_format(board, board_format_ret, bonus_cell)
                
                all_words_dict = {}
                for w, path in data["all_words_dict"].items():
                    all_words_dict[w] = [tuple(coord) for coord in path]
                    
                ratio = data.get("ratio", 0.0)
                if difficulty:
                    try:
                        dims_p = str(dimensions).lower().split('x')
                        d_cnt = int(dims_p[0]) if len(dims_p) == 3 else 1
                        r_cnt = int(dims_p[1] if len(dims_p) == 3 else dims_p[0]) if len(dims_p) >= 2 else 4
                        c_cnt = int(dims_p[2] if len(dims_p) == 3 else dims_p[1]) if len(dims_p) >= 2 else 4
                        achieved_cached_diff = BoardGenerator().get_difficulty_label(ratio, r_cnt, c_cnt, d_target, depth=d_cnt, min_word_length=min_l_int)
                        if _normalize_difficulty_base(achieved_cached_diff) != _normalize_difficulty_base(difficulty):
                            print(f"[BoardGen] Discarding compatible cached board for {dimensions}: ratio {ratio:.3f} is '{achieved_cached_diff}', expected '{_normalize_difficulty_base(difficulty)}'")
                            try: conn.close()
                            except: pass
                            conn = None
                            return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                    except Exception as _diff_chk_err:
                        print(f"[BoardGen] Warning checking cached difficulty: {_diff_chk_err}")

                dims_p = str(dimensions).lower().split('x')
                d_cnt = int(dims_p[0]) if len(dims_p) == 3 else 1
                if difficulty and _normalize_difficulty_base(difficulty) in ["Medium", "Hard"]:
                    if BoardGenerator()._has_ing_sequence(board, d_cnt):
                        print(f"[BoardGen] Discarding compatible cached board for {dimensions}: has forbidden 'ING' sequence on {difficulty}")
                        try: conn.close()
                        except: pass
                        conn = None
                        return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)

                final_bonus_word = data.get("final_bonus_word", "")
                if bonus_word_len:
                    target_bw_int = int(bonus_word_len)
                    if not final_bonus_word or len(final_bonus_word) != target_bw_int or final_bonus_word not in all_words or final_bonus_word.upper().endswith(('ING', 'INGS')) or 'ING' in final_bonus_word.upper():
                        exact_cands = [w for w in all_words if len(w) == target_bw_int and not w.upper().endswith(('ING', 'INGS')) and 'ING' not in w.upper()]
                        if exact_cands:
                            final_bonus_word = random.choice(exact_cands).upper()
                        else:
                            print(f"[BoardGen] Discarding compatible cached board for {dimensions}: no valid {target_bw_int}L bonus word on board")
                            try: conn.close()
                            except: pass
                            conn = None
                            return pop_compatible_cached_board(dimensions, dictionary, board_format, min_word_length, use_added_words, bonus_word_len, word_count_range, difficulty)
                
                params_obj = json.loads(matched_row['param_key'])
                print(f"[BoardGen] Serving COMPATIBLE CACHED board: {matched_row['param_key'][:120]}...")
                return (board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word, params_obj)
        
    except Exception as e:
        print(f"[BoardGen] Error popping compatible cached board: {e}")
    finally:
        if conn:
            try: conn.close()
            except: pass
    return None

def pop_cached_board(param_key_str):
    conn = None
    try:
        conn = get_db_connection(timeout=60.0, row_factory=sqlite3.Row)
        cursor = conn.cursor()
        
        while True:
            cursor.execute("SELECT id, board_json FROM pregenerated_boards WHERE param_key = ? ORDER BY id ASC LIMIT 1;", (param_key_str,))
            row = cursor.fetchone()
            if not row:
                break
                
            cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row['id'],))
            conn.commit()
            
            board_json = row['board_json']
            data = json.loads(board_json)
            board = data["board"]
            
            board_hash = get_board_hash(board)
            if not mark_board_hash_used(board_hash, conn=conn):
                print(f"[BoardGen] Discarding cached board (layout already used globally: {board_hash})")
                continue
            
            all_words = data.get("all_words") or data.get("words") or list((data.get("all_words_dict") or {}).keys())
            try:
                pk_data = json.loads(param_key_str)
                pk_min = int(pk_data.get('min_word_length', 3))
                pk_aw = bool(pk_data.get('use_added_words', False)) or ('+ AW' in str(pk_data.get('dictionary', '')).upper())
                pk_bw_len = int(pk_data.get('bonus_word_len', 0) or 0)
                pk_range = pk_data.get('word_count_range')
                pk_dict = str(pk_data.get('dictionary', 'NWL')).upper()
            except:
                pk_min = 3
                pk_aw = False
                pk_bw_len = 0
                pk_range = None
                pk_dict = 'NWL'

            playable_words = [w for w in all_words if len(w) >= pk_min]
            if 'CSW' not in pk_dict:
                try:
                    import word_validator
                    if hasattr(word_validator, 'word_validator'):
                        word_validator.word_validator.ensure_csw_loaded()
                        playable_words = [w for w in playable_words if not word_validator.word_validator.is_csw_only(w)]
                except Exception:
                    pass
            actual_count = len(playable_words)

            if pk_aw and actual_count < 300:
                print(f"[BoardGen] Discarding cached board for {param_key_str[:60]}: only {actual_count} words (< 300 required for added words)")
                continue
            if pk_range and not is_board_count_valid(actual_count, pk_range):
                print(f"[BoardGen] Discarding cached board for {param_key_str[:60]}: count {actual_count} outside range {pk_range}")
                continue
            matching_min_words = sum(1 for w in playable_words if len(w) == pk_min)
            if matching_min_words < 3:
                print(f"[BoardGen] Discarding cached board for {param_key_str[:60]}: only {matching_min_words} words of length {pk_min} (needed >= 3)")
                continue

            pk_diff = pk_data.get('difficulty', '')
            if pk_diff and _normalize_difficulty_base(pk_diff) in ["Medium", "Hard"]:
                is_3d_pk = isinstance(board, list) and len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list)
                depth_pk = 6 if is_3d_pk else 1
                if BoardGenerator()._has_ing_sequence(board, depth_pk):
                    print(f"[BoardGen] Discarding cached board for {param_key_str[:60]}: has forbidden 'ING' sequence on {pk_diff}")
                    continue

            bonus_cell = tuple(data["bonus_cell"]) if data.get("bonus_cell") else None
            board_format_ret = data.get("board_format_ret", "Normal")
            if not cached_mania_board_is_valid(board, board_format_ret):
                print(f"[BoardGen] Discarding cached board (lacks required mania abundance: {board_format_ret})")
                continue
            bonus_cell = _sanitize_special_tiles_for_format(board, board_format_ret, bonus_cell)
            
            all_words_dict = {}
            for w, path in data["all_words_dict"].items():
                all_words_dict[w] = [tuple(coord) for coord in path]
                
            ratio = data["ratio"]
            final_bonus_word = data["final_bonus_word"]
            if pk_bw_len > 0 and final_bonus_word and len(final_bonus_word) != pk_bw_len:
                exact_cands = [w for w in all_words if len(w) == pk_bw_len and not w.upper().endswith(('ING', 'INGS')) and 'ING' not in w.upper()]
                if exact_cands:
                    final_bonus_word = random.choice(exact_cands).upper()
            
            print(f"[BoardGen] Serving CACHED board for param_key: {param_key_str[:120]}...")
            return (board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word)
            
    except Exception as e:
        print(f"[BoardGen] Error checking/popping cached board: {e}")
    finally:
        if conn:
            try: conn.close()
            except: pass
    return None

def refill_board_cache_bg(generator_instance, param_key_str, target_count=3):
    """Background cache refill — THROTTLED to prevent CPU saturation on single-core VPS."""
    global ACTIVE_REFILLS, ACTIVE_REFILLS_LOCK
    
    # Clamp target count — 4 boards gives enough buffer for back-to-back pops
    target_count = min(target_count, 4)
    
    with ACTIVE_REFILLS_LOCK:
        # Global concurrency cap: allow only 1 concurrent refill thread to prevent CPU spikes
        if len(ACTIVE_REFILLS) >= 1:
            return
        if param_key_str in ACTIVE_REFILLS:
            return
        ACTIVE_REFILLS.add(param_key_str)
        
    def _worker():
        try:
            params = json.loads(param_key_str)
            dimensions = params["dimensions"]
            
            # Resolve dictionary and select a random bonus word based on length
            dictionary = params["dictionary"]
            bonus_word_len = params.get("bonus_word_len", 0)
            
            import random
            from word_validator import word_validator
            if str(dictionary).upper() == "CSW":
                word_validator.ensure_csw_loaded()
                if params.get('use_added_words'):
                    dictionary_set = word_validator.csw_words | word_validator.long_words | word_validator.added_words
                else:
                    dictionary_set = word_validator.csw_words
            else:
                if params.get('use_added_words'):
                    word_validator.ensure_csw_loaded()
                    dictionary_set = word_validator.nwl_words | word_validator.csw_words | word_validator.long_words | word_validator.added_words
                else:
                    dictionary_set = word_validator.nwl_words

            word_count_range = tuple(params["word_count_range"]) if isinstance(params["word_count_range"], list) else params["word_count_range"]
            board_format = params["board_format"]
            min_word_length = params["min_word_length"]
            difficulty = params["difficulty"]
            
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'morpheme.db')
            
            attempts = 0
            while True:
                # Check current count
                current_count = 0
                try:
                    with get_db() as conn:
                        cursor = conn.cursor()
                        cursor.execute("SELECT COUNT(*) FROM pregenerated_boards WHERE param_key = ?;", (param_key_str,))
                        row = cursor.fetchone()
                        if row:
                            current_count = row[0]
                except Exception as e:
                    print(f"[BoardGen] [Refill] Count query warning: {e}")
                
                if current_count >= target_count:
                    break
                    
                attempts += 1
                if attempts > 3:
                    print(f"[BoardGen] [Refill] Max attempts reached ({attempts}) for {param_key_str}. Stopping refill worker.")
                    break
                bw_len = bonus_word_len if (bonus_word_len and bonus_word_len > 0) else random.choice([6, 7, 8, 9, 10])
                potential_dict_words = [w for w in dictionary_set if len(w) == bw_len and not w.upper().endswith(('ING', 'INGS')) and 'ING' not in w.upper()]
                bonus_word = random.choice(potential_dict_words) if potential_dict_words else None

                # Generate a single board using backend logic (never compete with a live room generation)
                use_aw_val = bool(params.get('use_added_words', False))
                if not _BOARD_GEN_SERIAL_LOCK.acquire(blocking=False):
                    time.sleep(10.0)
                    continue
                try:
                    res = generator_instance._generate_board_internal(
                        dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length, difficulty, is_emergency=False, timeout=60, use_added_words=use_aw_val, mark_used=False
                    )
                finally:
                    _BOARD_GEN_SERIAL_LOCK.release()
                
                board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word = res
                bonus_cell = _sanitize_special_tiles_for_format(board, board_format_ret, bonus_cell)
                
                is_3d = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
                depth = 6 if is_3d else 1
                
                achieved_diff = generator_instance.get_difficulty_label(
                    ratio, 
                    len(board[0]) if is_3d else len(board), 
                    len(board[0][0]) if is_3d else len(board[0]), 
                    dictionary, 
                    depth, 
                    min_word_length=min_word_length
                )
                
                normalized_diff = _normalize_difficulty_base(difficulty)
                        
                if achieved_diff != normalized_diff:
                    print(f"[BoardGen] [Refill] Achieved difficulty '{achieved_diff}' differs from target '{normalized_diff}' (ratio={ratio:.4f}). Saving under '{achieved_diff}' key instead.")
                    insert_key_str = serialize_param_key(
                        dimensions, '', word_count_range, dictionary, board_format, min_word_length, achieved_diff, use_added_words=use_aw_val
                    )
                else:
                    insert_key_str = param_key_str
                    # Reset attempts counter on successful target match
                    attempts = 0
                
                if normalized_diff in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                    if generator_instance._has_ing_sequence(board, depth):
                        m_letter_refill = None
                        if "MANIA" in str(board_format_ret).upper():
                            parts_m = str(board_format_ret).strip().upper().split()
                            if len(parts_m) >= 2 and len(parts_m[0]) == 1 and parts_m[0].isalpha():
                                m_letter_refill = parts_m[0]
                        generator_instance._guarantee_no_ing(board, depth, protected_positions=None, mania_letter=m_letter_refill)
                        display_min = min_word_length
                        final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
                        all_words_dict = generator_instance._solve_board(
                            board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=use_aw_val
                        )
                        all_words = sorted(list(all_words_dict.keys()))
                        ratio = generator_instance.get_uniqueness_ratio(
                            board, 
                            all_words, 
                            len(board[0]) if is_3d else len(board), 
                            len(board[0][0]) if is_3d else len(board[0]), 
                            dictionary, 
                            depth
                        )

                playable_words = [w for w in all_words if len(w) >= min_word_length]
                d_str = str(dictionary).upper()
                if 'CSW' not in d_str:
                    try:
                        import word_validator
                        if hasattr(word_validator, 'word_validator'):
                            word_validator.word_validator.ensure_csw_loaded()
                            playable_words = [w for w in playable_words if not word_validator.word_validator.is_csw_only(w)]
                    except Exception:
                        pass
                actual_wc = len(playable_words)
                
                # Added words strictly requires >= 300 playable words
                if use_aw_val and actual_wc < 300:
                    print(f"[BoardGen] [Refill] Skipping board for Added Words: only {actual_wc} playable words (< 300 required).")
                    time.sleep(1.0)
                    continue

                matching_min_words = sum(1 for w in playable_words if len(w) == min_word_length)
                if matching_min_words < 3:
                    print(f"[BoardGen] [Refill] Skipping board: only {matching_min_words} words of length {min_word_length} (needed >= 3).")
                    time.sleep(1.0)
                    continue

                from spinner_set import SpinnerSet
                factual_wc_range = SpinnerSet.get_factchecked_wc_range(actual_wc, use_added_words=use_aw_val, dictionary=dictionary)
                
                insert_diff = achieved_diff if achieved_diff != normalized_diff else normalized_diff
                insert_key_str = serialize_param_key(
                    dimensions, '', factual_wc_range, dictionary, board_format, min_word_length, insert_diff, use_added_words=use_aw_val
                )
                
                board_data = {
                    "board": board,
                    "all_words": all_words,
                    "bonus_cell": list(bonus_cell) if bonus_cell else None,
                    "board_format_ret": board_format_ret,
                    "all_words_dict": all_words_dict,
                    "ratio": ratio,
                    "final_bonus_word": final_bonus_word,
                    "word_count_range": factual_wc_range
                }
                
                if not cached_mania_board_is_valid(board, board_format_ret):
                    print(f"[BoardGen] [Refill] Skipping board: lacks required mania abundance ({board_format_ret}).")
                    time.sleep(1.0)
                    continue

                # DEDUP GUARD: Never cache a board that has already been played.
                # Compute its hash and check used_boards before inserting.
                board_hash = get_board_hash(board)
                if is_board_hash_used(board_hash):
                    print(f"[BoardGen] [Refill] Skipping already-used board (hash={board_hash}) — generating a fresh one.")
                    time.sleep(1.0)
                    continue  # Loop back and generate a different board
                
                try:
                    with get_db() as conn:
                        conn.execute(
                            "INSERT OR IGNORE INTO pregenerated_boards (param_key, board_json, created_at, board_hash) VALUES (?, ?, ?, ?);",
                            (insert_key_str, json.dumps(board_data), time.time(), board_hash)
                        )
                except Exception as e:
                    print(f"[BoardGen] [Refill] Error inserting to DB: {e}")
                    time.sleep(1.0)

                    
                time.sleep(20.0)  # Throttle: 20s between background generations to prevent CPU spikes

        except Exception as e:
            print(f"[BoardGen] [Refill] Background worker error: {e}")
        finally:
            with ACTIVE_REFILLS_LOCK:
                ACTIVE_REFILLS.remove(param_key_str)
                
    t = threading.Thread(target=_worker, daemon=True)
    t.start()

def seed_pregenerated_cache_bg():
    """Background startup bootstrapper to pre-populate pregenerated_boards cache"""
    def _seed():
        import time
        time.sleep(30.0)  # Defer background seeding until app has fully booted and handled initial traffic
        bg = BoardGenerator()
        common_configs = [
            ("4x4", "NWL", (100, 200), "Normal", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Normal", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Normal", 4, "Medium", False),
            ("4x4", "CSW", (100, 200), "Normal", 4, "Medium", False),
            ("4x4", "NWL", (50, 100), "Normal", 5, "Medium", False),
            ("4x4", "CSW", (50, 100), "Normal", 5, "Medium", False),
            ("4x4", "NWL", (100, 200), "Normal", 5, "Medium", False),
            ("4x4", "CSW", (100, 200), "Normal", 5, "Medium", False),
            ("4x4", "NWL", (200, 300), "Normal", 5, "Medium", False),
            ("4x4", "CSW", (200, 300), "Normal", 5, "Medium", False),
            ("4x4", "NWL", (300, 400), "Normal", 5, "Medium", False),
            ("4x4", "CSW", (300, 400), "Normal", 5, "Medium", False),
            ("4x4", "NWL + AW", (300, 400), "Normal", 5, "Medium", True),
            ("4x4", "CSW + AW", (300, 400), "Normal", 5, "Medium", True),
            ("4x4", "NWL", (200, 300), "Normal", 3, "Hard", False),
            ("4x4", "CSW", (200, 300), "Normal", 3, "Easy", False),
            ("4x4", "NWL", (100, 200), "Checkerboard", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Checkerboard", 3, "Medium", False),
            ("4x4", "NWL", (200, 300), "Checkerboard", 3, "Medium", False),
            ("4x4", "CSW", (200, 300), "Checkerboard", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Equality Freq", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Equality Freq", 3, "Medium", False),
            ("4x4", "NWL", (200, 300), "Equality Freq", 3, "Medium", False),
            ("4x4", "CSW", (200, 300), "Equality Freq", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Either/Or", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Either/Or", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Valued Letters", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Valued Letters", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Bounce", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Mania", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Density", 3, "Easy", False),
            ("4x4", "NWL", (100, 200), "Density", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Density", 3, "Hard", False),
            ("4x4", "CSW", (100, 200), "Density", 3, "Easy", False),
            ("4x4", "CSW", (100, 200), "Density", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Density", 3, "Hard", False),
            ("4x4", "CSW", (100, 200), "Bonus Letter", 3, "Medium", False),
            ("4x4", "NWL", (100, 200), "Normal", 3, "Easy", False),
            ("4x4", "NWL", (100, 200), "Normal", 3, "Hard", False),
            ("4x4", "CSW", (100, 200), "Normal", 3, "Hard", False),
            ("4x4", "NWL", (100, 200), "Rotation", 3, "Medium", False),
            ("4x4", "CSW", (100, 200), "Penalty", 3, "Medium", False),
            ("4x4", "NWL + AW", (300, 400), "Normal", 3, "Medium", True),
            ("4x4", "CSW + AW", (300, 400), "Normal", 3, "Medium", True),
            ("4x4", "NWL + AW", (400, 500), "Checkerboard", 3, "Medium", True),
            ("4x4", "NWL + AW", (400, 500), "Equality Freq", 3, "Medium", True),
            ("4x4", "CSW + AW", (400, 500), "Valued Letters", 3, "Medium", True),
            ("4x6", "NWL", (100, 200), "Normal", 4, "Medium", False),
            ("4x6", "NWL", (200, 300), "Normal", 4, "Medium", False),
            ("4x6", "CSW", (200, 300), "Checkerboard", 4, "Medium", False),
            ("4x6", "NWL", (200, 300), "Equality Freq", 4, "Medium", False),
            ("4x6", "NWL", (100, 200), "Normal", 5, "Medium", False),
            ("4x6", "CSW", (100, 200), "Normal", 5, "Hard", False),
            ("4x6", "NWL", (50, 100), "Normal", 6, "Medium", False),
            ("4x6", "CSW", (50, 100), "Normal", 6, "Hard", False),
            ("4x6", "NWL", (100, 200), "Normal", 6, "Medium", False),
            ("4x6", "CSW", (100, 200), "Normal", 6, "Medium", False),
            ("4x6", "NWL", (200, 300), "Normal", 6, "Medium", False),
            ("4x6", "CSW", (200, 300), "Normal", 6, "Medium", False),
            ("4x6", "NWL", (300, 400), "Normal", 6, "Medium", False),
            ("4x6", "CSW", (300, 400), "Normal", 6, "Medium", False),
            ("4x6", "NWL + AW", (300, 400), "Normal", 6, "Medium", True),
            ("4x6", "CSW + AW", (300, 400), "Normal", 6, "Medium", True),
            ("4x6", "NWL + AW", (300, 400), "Normal", 4, "Medium", True),
            ("4x6", "NWL + AW", (300, 400), "Normal", 5, "Medium", True),
            ("4x6", "CSW + AW", (300, 400), "Normal", 4, "Medium", True),
            ("4x6", "CSW + AW", (300, 400), "Normal", 5, "Medium", True),
            ("4x6", "CSW + AW", (400, 500), "Normal", 4, "Medium", True),
            ("4x6", "CSW + AW", (400, 500), "Normal", 5, "Medium", True),
            ("5x7", "NWL", (200, 300), "Normal", 5, "Medium", False),
            ("5x7", "NWL", (300, 400), "Normal", 5, "Medium", False),
            ("5x7", "NWL", (300, 400), "Valued Letters", 5, "Medium", False),
            ("5x7", "CSW", (300, 400), "Valued Letters", 5, "Medium", False),
            ("5x7", "CSW", (300, 400), "Either/Or", 5, "Medium", False),
            ("5x7", "NWL", (300, 400), "Equality Freq", 5, "Medium", False),
            ("5x7", "CSW", (100, 200), "Normal", 6, "Hard", False),
            ("5x7", "NWL", (50, 100), "Normal", 7, "Medium", False),
            ("5x7", "NWL + AW", (300, 400), "Normal", 5, "Medium", True),
            ("5x7", "CSW + AW", (400, 500), "Normal", 5, "Medium", True),
            # 6x8 seeding is handled offline so 1-vCPU startup doesn't peg the GIL.
        ]
        # Hard-difficulty boards for Solo rooms (Solo pops by dimensions/dict/format/min-length/difficulty,
        # so these make the common Hard Solo configs instant instead of needing minutes of live search).
        _hard_min_lens = {"4x4": (3, 4, 5), "4x6": (4, 5, 6), "5x7": (5, 6, 7)}
        for _hd, _mls in _hard_min_lens.items():
            for _hdict in ("NWL", "CSW"):
                for _hfmt in ("Normal", "Density"):
                    for _hml in _mls:
                        common_configs.append((_hd, _hdict, (100, 200), _hfmt, _hml, "Hard", False))
        for dims, dict_name, wc_range, fmt, min_l, diff, use_aw in common_configs:
            try:
                p_key = serialize_param_key(dims, None, wc_range, dict_name, fmt, min_l, diff, use_added_words=use_aw)
                existing_cnt = 0
                try:
                    with get_db() as conn:
                        row = conn.execute("SELECT COUNT(*) FROM pregenerated_boards WHERE param_key = ?;", (p_key,)).fetchone()
                        if row:
                            existing_cnt = row[0]
                except Exception:
                    pass
                if existing_cnt >= 2:
                    continue
                refill_board_cache_bg(bg, p_key, target_count=2)
                time.sleep(10.0)  # Paced delay between seeding configs
            except Exception as e:
                print(f"[SeedBootstrapper] Error seeding {dims}: {e}")
    import threading
    threading.Thread(target=_seed, daemon=True).start()

class BoardGenerator:
    # Class-level cache for optimal board generation method per parameter set
    method_cache = {}

    def __init__(self):
        self.letters = [chr(65 + i) for i in range(26)]  # A-Z
        self.unique_sets = {}
        self.cube_neighbor_cache = None
        
        # Initialize the SQLite table for pre-generated boards
        try:
            with get_db() as conn:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS pregenerated_boards (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        param_key TEXT NOT NULL,
                        board_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        board_hash TEXT
                    );
                ''')
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS used_boards (
                        board_hash TEXT PRIMARY KEY,
                        used_at REAL NOT NULL
                    );
                ''')
                # MIGRATION FIRST: Add board_hash column if it doesn't exist yet
                try:
                    conn.execute('ALTER TABLE pregenerated_boards ADD COLUMN board_hash TEXT')
                except Exception:
                    pass  # Column already exists
                    
                conn.execute('CREATE INDEX IF NOT EXISTS idx_param_key ON pregenerated_boards(param_key);')
                # Unique index on board_hash — database-level guard against duplicate boards in cache
                conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_pregenerated_board_hash ON pregenerated_boards(board_hash);')

                # MIGRATION: Backfill board_hash for any existing rows that lack it
                try:
                    rows = conn.execute('SELECT id, board_json FROM pregenerated_boards WHERE board_hash IS NULL').fetchall()
                    for row_id, board_json in rows:
                        try:
                            data = json.loads(board_json)
                            h = get_board_hash(data['board'])
                            conn.execute('UPDATE pregenerated_boards SET board_hash = ? WHERE id = ?', (h, row_id))
                        except Exception:
                            pass
                    if rows:
                        print(f"[BoardGen] Backfilled board_hash for {len(rows)} pregenerated rows.")
                except Exception as mig_e:
                    print(f"[BoardGen] board_hash backfill error: {mig_e}")
        except Exception as e:
            print(f"[BoardGen] Error initializing pre-generated boards table: {e}")


    def _get_difficulty_set(self, dictionary_type):
        """Lazy-load and cache unique word sets for diff validation"""
        core_type = dictionary_type.upper()
        if "+ AW" in core_type or "+AW" in core_type:
            core_type = core_type.split("+")[0].strip()
        if core_type in ["AW", "ADDED_WORDS"]:
            from word_validator import word_validator
            return word_validator.added_words
        if core_type not in self.unique_sets:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            if core_type.startswith("UNIQUE"):
                path = os.path.join(base_dir, 'dictionaries', f"{core_type.lower()}.txt")
                path_alt = os.path.join(base_dir, 'dictionaries', f"{core_type}.txt")
            else:
                path = os.path.join(base_dir, 'dictionaries', f"unique{core_type}.txt")
                path_alt = os.path.join(base_dir, 'dictionaries', f"Unique{core_type}.txt")

            try:
                with open(path, "r") as f:
                    self.unique_sets[core_type] = set(line.strip().upper() for line in f if line.strip())
                print(f"[BoardGen] Loaded {len(self.unique_sets[core_type])} unique words for {core_type}")
            except Exception:
                try:
                    with open(path_alt, "r") as f:
                        self.unique_sets[core_type] = set(line.strip().upper() for line in f if line.strip())
                    print(f"[BoardGen] Loaded {len(self.unique_sets[core_type])} unique words for {core_type} (Alt Path)")
                except Exception:
                    print(f"[BoardGen] Warning: Unique set for {core_type} NOT FOUND at {path} or {path_alt}")
        return self.unique_sets.get(core_type, set())

    def _get_uniqueness_range(self, difficulty, rows=4, cols=4, dictionary="NWL", depth=1, min_word_length=3):
        """Get (min, max) ratio range for specified difficulty target."""
        difficulty = str(difficulty).split()[0].strip()
        if difficulty not in ["Easy", "Medium", "Hard"]:
            if "easy" in difficulty.lower() or "beginner" in difficulty.lower():
                difficulty = "Easy"
            elif "hard" in difficulty.lower() or "expert" in difficulty.lower() or "difficult" in difficulty.lower():
                difficulty = "Hard"
            else:
                difficulty = "Medium"
        is_5x7 = (rows == 5 and cols == 7) or (rows == 7 and cols == 5)
        is_6x8 = (rows == 6 and cols == 8) or (rows == 8 and cols == 6)
        is_4x6 = (rows == 4 and cols == 6) or (rows == 6 and cols == 4)
        is_cube = depth > 1
        if (rows == 4 and cols == 4 and depth == 1) or (rows * cols <= 16 and depth == 1):
            ranges = {
                "Easy": (0.0, 0.15),
                "Medium": (0.16, 0.29),
                "Hard": (0.30, 1.0)
            }
        elif is_4x6:
            ranges = {
                "Easy": (0.0, 0.25),
                "Medium": (0.26, 0.39),
                "Hard": (0.40, 1.0)
            }
        elif is_5x7:
            if min_word_length and int(min_word_length) >= 5:
                ranges = {
                    "Easy": (0.0, 0.14),
                    "Medium": (0.15, 0.32),
                    "Hard": (0.33, 1.0)
                }
            else:
                ranges = {
                    "Easy": (0.0, 0.22),
                    "Medium": (0.23, 0.36),
                    "Hard": (0.37, 1.0)
                }
        elif is_6x8 or is_cube:
            if min_word_length and int(min_word_length) >= 6:
                ranges = {
                    "Easy": (0.0, 0.15),
                    "Medium": (0.16, 0.33),
                    "Hard": (0.34, 1.0)
                }
            else:
                ranges = {
                    "Easy": (0.0, 0.24),
                    "Medium": (0.25, 0.38),
                    "Hard": (0.39, 1.0)
                }
        else:
            ranges = {
                "Easy": (0.0, 0.15),
                "Medium": (0.16, 0.29),
                "Hard": (0.30, 1.0)
            }
            
        base_range = ranges.get(difficulty, (0.0, 1.0))
        return base_range

    def get_uniqueness_ratio(self, board, all_words, rows=4, cols=4, dictionary="NWL", depth=1):
        """Calculate the uniqueness ratio for a given board and word list.
        User Requirement: Ratio of unique/hard words to all scorable words.
        Supports both traditional unique files (uniqueNWL.txt) and tally file divisions.
        """
        if not all_words:
            return 0.0

        d_upper = str(dictionary).upper()
        core_type = d_upper
        if "+ AW" in core_type or "+AW" in core_type:
            core_type = core_type.split("+")[0].strip()
        if core_type in ["AW", "ADDED_WORDS", "ALL"]:
            core_type = "NWL"

        from tally_divisions import is_tally_divisions_enabled, is_word_hard_by_tally
        use_tally = is_tally_divisions_enabled()

        if not use_tally:
            unique_set = self._get_difficulty_set(core_type)
            if not unique_set:
                return 0.0

        # USER REQUEST: For 4x4 and 4x6 boards, only pay attention to words 5 letters or longer
        if depth == 1 and ((rows == 4 and cols == 4) or (rows == 4 and cols == 6) or (rows == 6 and cols == 4)):
            filter_len = 5
        else:
            filter_len = 3

        # Resolve board using ONLY the base dictionary (ignoring custom added words entirely)
        min_len_val = min((len(w) for w in all_words), default=3)
        solve_depth = 25 if rows * cols <= 16 else 14
        
        base_solve = self._solve_board(
            board, core_type, (0, 99999), min_word_length=min_len_val, max_depth=solve_depth, store_paths=False, use_added_words=False
        )
        base_words = [w for w in base_solve.keys() if len(w) >= filter_len]
        
        count_relevant = len(base_words)
        if count_relevant == 0:
            return 0.0

        if use_tally:
            count_hard = sum(1 for w in base_words if is_word_hard_by_tally(w))
            return count_hard / count_relevant
        else:
            count_unique = sum(1 for w in base_words if w.upper() in unique_set)
            return count_unique / count_relevant

    def _calculate_uniqueness_ratio(self, board, dictionary="NWL", depth=1, bonus_cell=None, min_word_length=3, use_added_words=False):
        """Helper to calculate uniqueness ratio directly from board and params."""
        if not board:
            return 0.0
        is_3d = (depth > 1) or (len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list))
        if is_3d:
            rows, cols = 3, 3
            depth = 6
        else:
            rows = len(board)
            cols = len(board[0]) if rows > 0 and isinstance(board[0], (list, str)) else 4
        solve_depth = 25 if rows * cols <= 16 else 14
        core_type = str(dictionary).upper().replace('+ AW', '').replace('+AW', '').strip()
        if core_type in ["AW", "ADDED_WORDS", "ALL", ""]:
            core_type = "NWL"
        solved = self._solve_board(
            board, core_type, (0, 99999), min_word_length=min_word_length, max_depth=solve_depth, store_paths=False, timeout=3.0, bonus_cell=bonus_cell, use_added_words=use_added_words
        )
        return self.get_uniqueness_ratio(board, list(solved.keys()), rows=rows, cols=cols, dictionary=core_type, depth=depth)

    def get_difficulty_label(self, ratio, rows=4, cols=4, dictionary="NWL", depth=1, board=None, target_difficulty=None, min_word_length=3):
        """Derive difficulty label strictly from the uniqueness ratio achieved to ensure absolute parity."""
        try:
            rat_str = str(ratio).replace('%', '').strip()
            rat = float(rat_str) if rat_str else 0.0
            
            if rat > 1.0:
                rat = rat / 100.0
        except Exception as e:
            print(f"[BoardGen-Diff] ERROR parsing ratio '{ratio}': {e}")
            return "Easy" # Safe fallback
            
        # Dynamically fetch the shifted ranges from _get_uniqueness_range
        easy_min, easy_max = self._get_uniqueness_range("Easy", rows, cols, dictionary, depth, min_word_length)
        med_min, med_max = self._get_uniqueness_range("Medium", rows, cols, dictionary, depth, min_word_length)
        
        # Classify based on these exact shifted thresholds
        if rat <= easy_max:
            return "Easy"
        elif rat <= med_max:
            return "Medium"
        else:
            return "Hard"

    def _sanitize_rare_letters(self, board, depth=1, protected_positions=None, is_checkerboard=False, difficulty="Medium", board_format=None, mania_letter=None):
        """
        USER MANDATE: Ironclad enforcement of rare letter distribution.
        1. Max 1 of each super-rare (Q, Z, J, X, K) (0 if Easy difficulty).
        2. Max 3 TOTAL super-rare letters per board (0 if Easy difficulty) (New Hardening).
        3. EXCEPTION: If round format is Mania (e.g. 'X Mania'), the mania letter is NEVER capped!
        """
        active_mania = mania_letter or getattr(self, 'active_mania_letter', None)
        if not active_mania and board_format:
            bf_str = str(board_format).strip().upper()
            if "MANIA" in bf_str:
                parts = bf_str.split()
                if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                    active_mania = parts[0]
        rare_letters = {'Q', 'Z', 'J', 'X', 'K'}
        found_counts = {rl: 0 for rl in rare_letters}
        total_rares_found = 0
        
        # If Easy difficulty, forbid any rare letters unless they are part of the protected bonus word or active mania
        max_per_rare = 0 if difficulty == "Easy" else 1
        max_total_rares = 0 if difficulty == "Easy" else 3
        
        rows = len(board) if depth == 1 else len(board[0])
        cols = len(board[0]) if depth == 1 else len(board[0][0])
        
        # Protected set for bonus word
        protected = set(protected_positions) if (protected_positions and isinstance(protected_positions, (list, tuple, set))) else set()
        
        sanitized_count = 0
        for f in range(depth):
            for r in range(rows):
                for c in range(cols):
                    cell = str(board[f][r][c] if depth > 1 else board[r][c])
                    
                    # Check for ANY rare letter in the cell (handles "QU" or "Q")
                    replaced_in_this_cell = False
                    for rl in rare_letters:
                        if rl in cell:
                            if active_mania and rl == active_mania:
                                continue
                            # Is this letter redundant or exceeding total cap?
                            is_redundant = (found_counts[rl] >= max_per_rare)
                            is_over_total_cap = (total_rares_found >= max_total_rares)
                            
                            if is_redundant or is_over_total_cap:
                                if (f, r, c) in protected or (r, c) in protected:
                                    # Protected bonus word letters are ALWAYS kept
                                    found_counts[rl] += 1
                                    total_rares_found += 1
                                    continue
                                
                                # REPLACE IT with a pool of playable mid-tier consonants or vowels
                                # If checkerboard, only replace consonants with consonants!
                                if is_checkerboard:
                                    replacements = ["F", "H", "C", "P", "M", "R", "S", "T"]
                                else:
                                    replacements = ["F", "H", "C", "P", "M", "E", "A", "I", "R", "S", "T"]
                                new_char = random.choice(replacements)
                                if depth > 1: board[f][r][c] = new_char
                                else: board[r][c] = new_char
                                print(f"[BoardGen] 🛡️ Sanitizer: Replaced redundant/excess '{rl}' at {(f,r,c) if depth > 1 else (r,c)} with '{new_char}'")
                                sanitized_count += 1
                                replaced_in_this_cell = True
                                break # Exit rl loop for this cell
                            else:
                                found_counts[rl] += 1
                                total_rares_found += 1
                    
                    if replaced_in_this_cell:
                        continue
        if sanitized_count > 0:
            print(f"[BoardGen] 🛡️ Sanitizer replaced {sanitized_count} redundant rare letters.")

    def _sanitize_letter_abundances(self, board, depth=1, board_format="Normal", protected_positions=None, is_checkerboard=False):
        """
        USER MANDATE: Ironclad enforcement that NO letter may have an abundance (high count)
        on the board unless the round's format is specifically that letter's Mania format (e.g. "S Mania").
        
        This prevents weird high-density clusters of consonants like 'W' or 'S' on Normal/Non-Mania boards.
        """
        # Determine current Mania letter if any
        safe_format = str(board_format or "Normal").strip().upper()
        mania_letter = None
        if "MANIA" in safe_format:
            parts = safe_format.split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                mania_letter = parts[0]

        rows = len(board) if depth == 1 else len(board[0])
        cols = len(board[0]) if depth == 1 else len(board[0][0])
        grid_size = rows * cols
        protected = set(protected_positions) if (protected_positions and isinstance(protected_positions, (list, tuple, set))) else set()

        total_cells = grid_size * depth
        
        # --- VOWEL/CONSONANT RATIO SANITIZATION ---
        if not is_checkerboard:
            VOWELS = {"A", "E", "I", "O", "U"}
            is_vowel_mania = (mania_letter is not None and mania_letter in VOWELS)
            
            # Normal boards: max vowels is 45% of total cells
            max_vowels = int(total_cells * 0.45)
            # All boards (including vowel mania): max vowels is 55% of total cells (min 45% consonants floor)
            max_vowels_mania = int(total_cells * 0.55)
            
            allowed_max_vowels = max_vowels_mania if is_vowel_mania else max_vowels
            
            # Count current vowels on board and collect non-protected vowel positions
            vowel_positions = []
            total_vowels_count = 0
            for f in range(depth):
                for r in range(rows):
                    for c in range(cols):
                        cell = board[f][r][c] if depth > 1 else board[r][c]
                        cell_vowel_count = sum(1 for char in cell if char.upper() in VOWELS)
                        total_vowels_count += cell_vowel_count
                        
                        if len(cell) == 1 and cell.upper() in VOWELS:
                            pos = (f, r, c) if depth > 1 else (r, c)
                            if pos not in protected:
                                vowel_positions.append((pos, cell.upper()))
                                
            excess_vowels = total_vowels_count - allowed_max_vowels
            if excess_vowels > 0 and vowel_positions:
                print(f"[BoardGen] Excess vowels detected ({total_vowels_count} > {allowed_max_vowels}). Replacing {excess_vowels} vowels with consonants...")
                random.shuffle(vowel_positions)
                
                consonants_pool = [c for c in "BCDFGHJKLMNPQRSTVWXYZ" if c != mania_letter]
                c_pool = [c for c in consonants_pool if c not in {"Q", "Z", "J", "X", "K"}]
                
                to_replace_vowels = vowel_positions[:excess_vowels]
                for pos, orig_vowel in to_replace_vowels:
                    new_consonant = random.choice(c_pool)
                    if depth > 1:
                        f, r, c = pos
                        board[f][r][c] = new_consonant
                    else:
                        r, c = pos
                        board[r][c] = new_consonant
                    print(f"[BoardGen] Replaced excess vowel '{orig_vowel}' at {pos} with consonant '{new_consonant}'")
        
        letter_counts = {}
        for f in range(depth):
            for r in range(rows):
                for c in range(cols):
                    cell = board[f][r][c] if depth > 1 else board[r][c]
                    for char in cell:
                        if char.isalpha():
                            letter_counts[char.upper()] = letter_counts.get(char.upper(), 0) + 1

        sanitized_count = 0
        
        VOWELS = {"A", "E", "I", "O", "U"}
        COMMON_CONSONANTS = {"S", "T", "R", "N", "L", "D"}
        
        def get_limit(letter):
            if letter == mania_letter:
                return 9999
            if letter in VOWELS:
                return max(4, int(total_cells * 0.18))
            if letter in COMMON_CONSONANTS:
                return max(3, int(total_cells * 0.12))
            return max(2, int(total_cells * 0.09))

        consonants_pool = [c for c in "BCDFGHJKLMNPQRSTVWXYZ" if c != mania_letter]
        vowels_pool = [v for v in "AEIOU" if v != mania_letter]

        for letter, count in list(letter_counts.items()):
            limit = get_limit(letter)
            if count > limit:
                positions = []
                for f in range(depth):
                    for r in range(rows):
                        for c in range(cols):
                            cell = board[f][r][c] if depth > 1 else board[r][c]
                            if cell == letter:
                                pos = (f, r, c) if depth > 1 else (r, c)
                                if pos not in protected:
                                    positions.append(pos)
                
                random.shuffle(positions)
                
                excess = count - limit
                to_replace = positions[:excess]
                
                for pos in to_replace:
                    new_char = None
                    is_vowel = (letter in VOWELS)
                    
                    for _ in range(50):
                        if is_checkerboard or is_vowel:
                            if is_vowel:
                                cand = random.choice(vowels_pool)
                            else:
                                cand = random.choice(consonants_pool)
                        else:
                            cand = random.choice(vowels_pool + consonants_pool)
                            
                        if letter_counts.get(cand, 0) < get_limit(cand):
                            new_char = cand
                            break
                            
                    if not new_char:
                        new_char = random.choice(vowels_pool if is_vowel else consonants_pool)
                        
                    if depth > 1:
                        f, r, c = pos
                        board[f][r][c] = new_char
                    else:
                        r, c = pos
                        board[r][c] = new_char
                        
                    letter_counts[letter] -= 1
                    letter_counts[new_char] = letter_counts.get(new_char, 0) + 1
                    sanitized_count += 1
                    print(f"[BoardGen] 🛡️ Sanitizer: Replaced excess '{letter}' ({count}/{limit}) at {pos} with '{new_char}'")

        if sanitized_count > 0:
            print(f"[BoardGen] 🛡️ Sanitizer: Replaced a total of {sanitized_count} excess letters to enforce non-abundance.")

    def _sanitize_forbidden_sequences(self, board, depth=1, protected_positions=None, is_checkerboard=False):
        """
        USER MANDATE: Break up any "ING" sequences on Medium/Hard boards.
        """
        is_3d = (depth > 1) or (len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list))
        depth_val = 6 if (len(board) == 6 and is_3d) else depth
        rows = len(board[0]) if is_3d else len(board)
        cols = len(board[0][0]) if is_3d else len(board[0])
        
        protected = set()
        if protected_positions and isinstance(protected_positions, (list, tuple, set)):
            for cell in protected_positions:
                if isinstance(cell, (list, tuple)):
                    protected.add(tuple(cell))
                else:
                    protected.add(cell)

        sequence = "ING"
        seq_len = len(sequence)

        # Loop until no forbidden sequences are found
        max_attempts = 200
        sanitized_count = 0
        for attempt_idx in range(max_attempts):
            found_any = False
            made_progress = False
            
            def find_path(idx, r, c, f, current_path):
                if idx == seq_len:
                    if protected and all(p in protected for p in current_path):
                        return None
                    return current_path
                target = sequence[idx]
                if is_3d:
                    neighbors = self._get_cube_neighbors(f, r, c)
                else:
                    neighbors = []
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < rows and 0 <= nc < cols:
                                neighbors.append((0, nr, nc))
                for nf, nr, nc in neighbors:
                    pos = (nf, nr, nc) if is_3d else (nr, nc)
                    if pos not in current_path:
                        val = board[nf][nr][nc] if is_3d else board[nr][nc]
                        options = str(val).upper().split('/')
                        if target in options:
                            res = find_path(idx + 1, nr, nc, nf, current_path + [pos])
                            if res: return res
                return None

            for f in range(depth_val):
                for r in range(rows):
                    for c in range(cols):
                        val = board[f][r][c] if is_3d else board[r][c]
                        options = str(val).upper().split('/')
                        if sequence[0] in options:
                            pos = (f, r, c) if is_3d else (r, c)
                            path = find_path(1, r, c, f, [pos])
                            if path:
                                found_any = True
                                replaced = False
                                for p in path:
                                    if p not in protected:
                                        if is_checkerboard:
                                            # Keep the same vowel/consonant type!
                                            orig_char = sequence[path.index(p)]
                                            is_v = orig_char in "AEIOU"
                                            if is_v:
                                                replacements = ["A", "E", "O", "U"]
                                            else:
                                                replacements = ["S", "T", "R", "L", "C", "P"]
                                        else:
                                            replacements = ["A", "E", "O", "S", "T", "R", "L", "C", "P"]
                                        new_char = random.choice(replacements)
                                        if is_3d: board[p[0]][p[1]][p[2]] = new_char
                                        else: board[p[0]][p[1]] = new_char
                                        replaced = True
                                        made_progress = True
                                        print(f"[BoardGen] 🛡️ Sequence Sanitizer: Broke 'ING' by replacing '{sequence[path.index(p)]}' at {p} with '{new_char}'")
                                        sanitized_count += 1
                                        break
                                if not replaced:
                                    print(f"[BoardGen] ⚠️ Sequence Sanitizer: Could not break 'ING' because all tiles are protected!")
                                break
                    if found_any: break
                if found_any: break
            
            if not found_any or not made_progress:
                break
                
        if attempt_idx == max_attempts - 1:
            print(f"[BoardGen] ⚠️ Sequence Sanitizer reached max attempts ({max_attempts}). Some ING sequences may remain.")

    def _guarantee_no_ing(self, board, depth=1, protected_positions=None, mania_letter=None):
        """Absolutely, ironclad guarantee that no 'ING' sequence remains on the board."""
        is_3d = (depth > 1) or (len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list))
        depth_val = 6 if (len(board) == 6 and is_3d) else depth
        R = len(board[0]) if is_3d else len(board)
        C = len(board[0][0]) if is_3d else len(board[0])
        
        m_char = (mania_letter or getattr(self, 'active_mania_letter', None))
        if m_char:
            m_char = str(m_char).strip().upper()

        protected = set()
        if protected_positions and isinstance(protected_positions, (list, tuple, set)):
            for cell in protected_positions:
                if isinstance(cell, (list, tuple)):
                    protected.add(tuple(cell))

        # Always protect cells containing the mania letter so sequence sanitizer never reduces abundance
        if m_char:
            for f in range(depth_val):
                for r in range(R):
                    for c in range(C):
                        val = board[f][r][c] if is_3d else board[r][c]
                        if str(val).upper() == m_char:
                            pos = (f, r, c) if is_3d else (r, c)
                            protected.add(pos)

        # If it has "ING" sequence, break it up by replacing one of the tiles (preferably unprotected, but force-replace if needed)
        for _ in range(50):
            if not self._has_ing_sequence(board, depth):
                break
                
            # Scan and find the first ING path
            found_path = None
            
            def find_path(idx, r, c, f, current_path):
                if idx == 3:
                    return current_path
                target = "ING"[idx]
                if is_3d:
                    neighbors = self._get_cube_neighbors(f, r, c)
                else:
                    neighbors = []
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if dr == 0 and dc == 0: continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < R and 0 <= nc < C:
                                neighbors.append((0, nr, nc))
                for nf, nr, nc in neighbors:
                    pos = (nf, nr, nc) if is_3d else (nr, nc)
                    if pos not in current_path:
                        val = board[nf][nr][nc] if is_3d else board[nr][nc]
                        options = str(val).upper().split('/')
                        if target in options:
                            res = find_path(idx + 1, nr, nc, nf, current_path + [pos])
                            if res: return res
                return None

            for f in range(depth_val):
                for r in range(R):
                    for c in range(C):
                        val = board[f][r][c] if is_3d else board[r][c]
                        options = str(val).upper().split('/')
                        if 'I' in options:
                            pos = (f, r, c) if is_3d else (r, c)
                            found_path = find_path(1, r, c, f, [pos])
                            if found_path:
                                break
                    if found_path: break
                if found_path: break
                
            if found_path:
                # We have the path, let's break it!
                # Try unprotected cells first, then fallback to any cell in the path (excluding mania letter)
                break_cell = None
                for p in found_path:
                    if p not in protected:
                        break_cell = p
                        break
                if not break_cell:
                    # Fallback: pick any cell in found_path that does not contain m_char
                    non_mania_cells = []
                    for p in found_path:
                        val = board[p[0]][p[1]][p[2]] if is_3d else board[p[0]][p[1]]
                        if not m_char or str(val).upper() != m_char:
                            non_mania_cells.append(p)
                    if non_mania_cells:
                        break_cell = non_mania_cells[-1] # Pick the G or I tile
                    else:
                        break_cell = found_path[-1] # Absolute fallback if all cells were somehow m_char
                
                # Replace with a safe, non-ING letter. Standard replacements: 'P', 'R', 'L', 'S', 'T', 'C', 'M'
                safe_replacements = [ch for ch in ['P', 'R', 'L', 'S', 'T', 'C', 'M'] if not (m_char and ch == m_char)]
                new_char = random.choice(safe_replacements or ['P', 'R', 'L'])
                # If Either/Or is used, keep it as a safe single character to avoid further complexity
                if is_3d:
                    board[break_cell[0]][break_cell[1]][break_cell[2]] = new_char
                else:
                    board[break_cell[0]][break_cell[1]] = new_char
                print(f"[BoardGen] 🛡️ GUARANTEE: Force broke 'ING' sequence at {break_cell} with '{new_char}'")

    def _is_creating_forbidden_sequence(self, board, char, r, c, f, target_seq="ING", depth=1):
        """Highly optimized local check to see if placing 'char' at (r, c, f) creates forbidden sequence."""
        # 1. Base check: is char even in the forbidden set?
        if char not in target_seq:
            return False

        is_3d = depth > 1
        if is_3d:
            if not board: return False
            depth_val = len(board)
            if depth_val == 0: return False
            if f >= len(board) or board[f] is None: return False
            rows_val = len(board[f])
            if r >= rows_val or board[f][r] is None: return False
            cols_val = len(board[f][r])
        else:
            if not board: return False
            depth_val = 1
            rows_val = len(board)
            cols_val = len(board[0]) if rows_val > 0 else 0

        def get_val(nf, nr, nc):
            try:
                if is_3d:
                    if 0 <= nf < len(board) and 0 <= nr < len(board[nf]) and 0 <= nc < len(board[nf][nr]):
                        return board[nf][nr][nc]
                else:
                    if 0 <= nr < len(board) and 0 <= nc < len(board[nr]):
                        return board[nr][nc]
            except (IndexError, TypeError):
                pass
            return None

        def has_char(nf, nr, nc, target_char):
            val = get_val(nf, nr, nc)
            if val is None:
                return False
            options = str(val).upper().split('/')
            return target_char.upper() in options

        # 2. Local neighborhood check for "ING" specifically
        # Case A: Placing 'I'
        if char == "I":
            # Need N-G neighbor chain
            neighbors = []
            if depth_val == 6:  # Cube surface
                neighbors = self._get_cube_neighbors(f, r, c)
            else:
                for df in ([-1, 0, 1] if is_3d else [0]):
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if df == 0 and dr == 0 and dc == 0:
                                continue
                            nf, nr, nc = f + df, r + dr, c + dc
                            if 0 <= nf < depth_val and 0 <= nr < rows_val and 0 <= nc < cols_val:
                                neighbors.append((nf, nr, nc))

            for nf, nr, nc in neighbors:
                if has_char(nf, nr, nc, "N"):
                    # Search for G neighbor of THIS N
                    n2_neighbors = []
                    if depth_val == 6:
                        n2_neighbors = self._get_cube_neighbors(nf, nr, nc)
                    else:
                        for d2f in ([-1, 0, 1] if is_3d else [0]):
                            for d2r in [-1, 0, 1]:
                                for d2c in [-1, 0, 1]:
                                    if d2f == 0 and d2r == 0 and d2c == 0:
                                        continue
                                    n2f, n2r, n2c = nf + d2f, nr + d2r, nc + d2c
                                    if 0 <= n2f < depth_val and 0 <= n2r < rows_val and 0 <= n2c < cols_val:
                                        n2_neighbors.append((n2f, n2r, n2c))

                    for n2f, n2r, n2c in n2_neighbors:
                        if (n2f, n2r, n2c) == (f, r, c):
                            continue  # Don't revisit 'I'
                        if has_char(n2f, n2r, n2c, "G"):
                            return True
        # Case B: Placing 'N'
        elif char == "N":
            # Need 'I' neighbor AND 'G' neighbor
            has_i = False
            has_g = False

            neighbors = []
            if is_3d and depth_val == 6:
                neighbors = self._get_cube_neighbors(f, r, c)
            else:
                for df in ([-1, 0, 1] if is_3d else [0]):
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if df == 0 and dr == 0 and dc == 0:
                                continue
                            nf, nr, nc = f + df, r + dr, c + dc
                            if 0 <= nf < depth_val and 0 <= nr < rows_val and 0 <= nc < cols_val:
                                neighbors.append((nf, nr, nc))

            for nf, nr, nc in neighbors:
                if has_char(nf, nr, nc, "I"):
                    has_i = True
                if has_char(nf, nr, nc, "G"):
                    has_g = True
                if has_i and has_g:
                    return True
        # Case C: Placing 'G'
        elif char == "G":
            # Need N-I neighbor chain
            neighbors = []
            if is_3d and depth_val == 6:
                neighbors = self._get_cube_neighbors(f, r, c)
            else:
                for df in ([-1, 0, 1] if is_3d else [0]):
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if df == 0 and dr == 0 and dc == 0:
                                continue
                            nf, nr, nc = f + df, r + dr, c + dc
                            if 0 <= nf < depth_val and 0 <= nr < rows_val and 0 <= nc < cols_val:
                                neighbors.append((nf, nr, nc))

            for nf, nr, nc in neighbors:
                if has_char(nf, nr, nc, "N"):
                    n2_neighbors = []
                    if is_3d and depth_val == 6:
                        n2_neighbors = self._get_cube_neighbors(nf, nr, nc)
                    else:
                        for d2f in ([-1, 0, 1] if is_3d else [0]):
                            for d2r in [-1, 0, 1]:
                                for d2c in [-1, 0, 1]:
                                    if d2f == 0 and d2r == 0 and d2c == 0:
                                        continue
                                    n2f, n2r, n2c = nf + d2f, nr + d2r, nc + d2c
                                    if 0 <= n2f < depth_val and 0 <= n2r < rows_val and 0 <= n2c < cols_val:
                                        n2_neighbors.append((n2f, n2r, n2c))

                    for n2f, n2r, n2c in n2_neighbors:
                        if (n2f, n2r, n2c) == (f, r, c):
                            continue
                        if has_char(n2f, n2r, n2c, "I"):
                            return True

        # PROSCRIBED SEQUENCES: SEX, FUCK, SHIT, etc. (Safety & Public Friendly boards)
        # Check if placing 'char' at (f,r,c) completes ANY word in this list
        # Simple adjacency check (covers rows, cols, diagonals)
        proscribed = ["SEX", "FUCK", "CUNT", "SHIT", "LUBE", "PORN", "COCK", "DICK", "BONE", "PISS", "CLIT"]
        for p_word in proscribed:
            p_len = len(p_word)
            if char in p_word:
                # Potential match. Check recursively for neighbors that complete the sequence.
                p_idx = p_word.index(char)

                # Simple neighborhood check for adjacent letters from p_word
                prev_t = p_word[p_idx - 1] if p_idx > 0 else None
                next_t = p_word[p_idx + 1] if p_idx < p_len - 1 else None

                for df in ([-1, 0, 1] if depth_val > 1 else [0]):
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            if df == 0 and dr == 0 and dc == 0:
                                continue
                            nf, nr, nc = f + df, r + dr, c + dc
                            if 0 <= nf < depth_val and 0 <= nr < rows_val and 0 <= nc < cols_val:
                                v_val = get_val(nf, nr, nc)
                                if v_val:
                                    v_opts = str(v_val).upper().split('/')
                                    if (prev_t and prev_t in v_opts) or (next_t and next_t in v_opts):
                                        # High probability of forming the word. Block.
                                        return True
        return False

    def _has_forbidden_sequence(self, board, sequence="ING", depth=1):
        """Perform a board-wide scan for a forbidden sequence."""
        is_3d = (depth > 1) or (len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list))
        depth_val = 6 if (len(board) == 6 and is_3d) else depth
        rows, cols = (len(board[0]), len(board[0][0])) if is_3d else (len(board), len(board[0]))
        seq_len = len(sequence)

        def find_next(idx, r, c, f, visited, d_val):
            if idx == seq_len:
                return True
            target = sequence[idx]
            for df in ([-1, 0, 1] if d_val > 1 else [0]):
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if df == 0 and dr == 0 and dc == 0:
                            continue
                        nf, nr, nc = f + df, r + dr, c + dc
                        if 0 <= nf < d_val and 0 <= nr < rows and 0 <= nc < cols and (nf, nr, nc) not in visited:
                            val = board[nf][nr][nc] if d_val > 1 else board[nr][nc]
                            if val == target:
                                visited.add((nf, nr, nc))
                                if find_next(idx + 1, nr, nc, nf, visited, d_val):
                                    return True
                                visited.remove((nf, nr, nc))
            return False

        for f in range(depth_val):
            for r in range(rows):
                for c in range(cols):
                    val = board[f][r][c] if depth_val > 1 else board[r][c]
                    if val == sequence[0]:
                        if find_next(1, r, c, f, {(f, r, c)}, depth_val):
                            return True
        return False

    def _has_ing_sequence(self, b, depth=1, protected_positions=None):
        """Highly optimized board-wide scan for 'ING' sequence supporting Either/Or formats."""
        is_3d = (depth > 1) or (len(b) == 6 and isinstance(b[0], list) and isinstance(b[0][0], list))
        depth_val = 6 if (len(b) == 6 and is_3d) else depth
        R = len(b[0]) if is_3d else len(b)
        C = len(b[0][0]) if is_3d else len(b[0])

        protected = set()
        if protected_positions and isinstance(protected_positions, (list, tuple, set)):
            for cell in protected_positions:
                if isinstance(cell, (list, tuple)):
                    protected.add(tuple(cell))
                else:
                    protected.add(cell)

        def dfs(r, c, f, idx, visited):
            if idx == 3:
                return True
            if is_3d:
                neighbors = self._get_cube_neighbors(f, r, c)
            else:
                neighbors = []
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0: continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < R and 0 <= nc < C:
                            neighbors.append((0, nr, nc))
            for nf, nr, nc in neighbors:
                pos = (nf, nr, nc) if is_3d else (nr, nc)
                if pos not in visited:
                    cell_char = str(b[nf][nr][nc] if is_3d else b[nr][nc]).upper()
                    options = cell_char.split('/')
                    if "ING"[idx] in options:
                        visited.add(pos)
                        if dfs(nr, nc, nf, idx + 1, visited):
                            return True
                        visited.remove(pos)
            return False

        for f in range(depth_val):
            for r in range(R):
                for c in range(C):
                    cell_char = str(b[f][r][c] if is_3d else b[r][c]).upper()
                    options = cell_char.split('/')
                    if 'I' in options:
                        pos = (f, r, c) if is_3d else (r, c)
                        visited = {pos}
                        if dfs(r, c, f, 1, visited):
                            return True
        return False

    def _count_forbidden_sequence(self, board, sequence="ING", depth=1):
        """Count the number of times a sequence occurs on the entire board."""
        is_3d = (depth > 1) or (len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list))
        depth_val = 6 if (len(board) == 6 and is_3d) else depth
        rows, cols = (len(board[0]), len(board[0][0])) if is_3d else (len(board), len(board[0]))
        seq_len = len(sequence)

        def find_next(idx, r, c, f, visited, d_val):
            if idx == seq_len:
                return 1
            target = sequence[idx]
            paths = 0
            for df in ([-1, 0, 1] if d_val > 1 else [0]):
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if df == 0 and dr == 0 and dc == 0:
                            continue
                        nf, nr, nc = f + df, r + dr, c + dc
                        if 0 <= nf < d_val and 0 <= nr < rows and 0 <= nc < cols and (nf, nr, nc) not in visited:
                            val = board[nf][nr][nc] if d_val > 1 else board[nr][nc]
                            if val == target:
                                visited.add((nf, nr, nc))
                                paths += find_next(idx + 1, nr, nc, nf, visited, d_val)
                                visited.remove((nf, nr, nc))
            return paths

        cnt = 0
        for f in range(depth_val):
            for r in range(rows):
                for c in range(cols):
                    val = board[f][r][c] if depth_val > 1 else board[r][c]
                    if val == sequence[0]:
                        cnt += find_next(1, r, c, f, {(f, r, c)}, depth_val)
        return cnt

    def _select_strategy(self, dimensions, min_words, max_words, difficulty, min_word_length, is_emergency=False):
        """Standard methodology selection based on empirical analysis of 200+ parameter sets.
        USER REQUEST: For emergencies, always use FastReRoll to keep UI responsive.
        """
        if is_emergency:
            return "FastReRoll"
            
        parts = dimensions.split("x")
        if len(parts) == 3:
            depth, rows, cols = map(int, parts)
        else:
            rows, cols = map(int, parts)
            depth = 1

        # Small grids targeting uniqueness (Hard) or high density (Medium 100+)
        if rows * cols <= 25:
            # User Request Fix: High word count targets or Medium/Hard difficulty on small grids MUST use IO to hit range reliably
            if difficulty in ["Medium", "Hard"] or min_words >= 100:
                return "StepwiseOptimization"
            # On small grids (4x4), FastReRoll can hit low-count Easy targets easily
            return "FastReRoll"

        if rows * cols >= 35:
            # User Request: On large grids, standard random generation is way too dense (600+ words).
            # We MUST use IO to effectively target restricted counts (like 50-100 or 100-200).
            # For 200+ counts, standard generation satisfies the requirement instantly.
            if max_words < 500:
                return "StepwiseOptimization"
            return "FastReRoll"

        # Large grids OR high density targets (200+) need optimization
        if difficulty == "Hard" or min_words >= 200:
            return "StepwiseOptimization"

        # Standard large grid density
        return "FastReRoll"

    def _ensure_exact_bonus_word(
        self, board, all_words_dict, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_aw_flag, bonus_cell=None, difficulty="Medium", exclude=None
    ):
        """Guarantee that the returned bonus word is on the board and strictly matches the requested bonus_word length."""
        import random
        from word_validator import word_validator

        exclude_set = set()
        if exclude:
            if isinstance(exclude, (list, tuple, set)):
                for e in exclude:
                    if e: exclude_set.add(str(e).upper().strip())
            else:
                exclude_set.add(str(exclude).upper().strip())

        req_len = 8
        if isinstance(bonus_word, str) and len(bonus_word.strip()) >= 3:
            req_len = len(bonus_word.strip())
        elif isinstance(bonus_word, int) and bonus_word >= 3:
            req_len = int(bonus_word)
        req_len = max(int(min_word_length or 3), min(10, req_len))

        # 1. Check if requested bonus_word is already in all_words_dict with exact length and not excluded
        if isinstance(bonus_word, str) and len(bonus_word.strip()) == req_len:
            bw_up = bonus_word.strip().upper()
            if bw_up in all_words_dict and not bw_up.endswith(("ING", "INGS")) and "ING" not in bw_up and bw_up not in exclude_set:
                return bw_up, all_words_dict

        # 2. Check if any word in all_words_dict has the exact requested length (excluding ING/INGS and exclude_set)
        exact_clean = [w for w in all_words_dict if len(w) == req_len and not w.upper().endswith(("ING", "INGS")) and "ING" not in w.upper() and w.upper() not in exclude_set]
        if exact_clean:
            return random.choice(exact_clean).upper(), all_words_dict

        exact_any = [w for w in all_words_dict if len(w) == req_len and "ING" not in w.upper() and w.upper() not in exclude_set]
        if exact_any:
            return random.choice(exact_any).upper(), all_words_dict

        # 3. Embed an exact-length bonus word onto the board and re-solve
        d_up = str(dictionary).upper()
        if "CSW" in d_up:
            word_validator.ensure_csw_loaded()
            pool_set = word_validator.csw_words
        else:
            pool_set = word_validator.nwl_words

        cands = [w for w in pool_set if len(w) == req_len and not w.endswith(("ING", "INGS")) and "ING" not in w and "Q" not in w and w.upper() not in exclude_set]
        if not cands:
            cands = [w for w in pool_set if len(w) == req_len and not w.endswith(("ING", "INGS")) and "ING" not in w and "Q" not in w]

        if cands:
            random.shuffle(cands)
            for cand_word in cands[:15]:
                emb = self._embed_bonus_word_cube(board, cand_word, is_checkerboard=is_checkerboard) if depth > 1 else self._embed_bonus_word(board, cand_word, is_checkerboard=is_checkerboard)
                if emb:
                    norm_d = _normalize_difficulty_base(difficulty)
                    if norm_d in ["Medium", "Hard"] and self._has_ing_sequence(board, depth):
                        self._guarantee_no_ing(board, depth, protected_positions=None)
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=use_aw_flag
                    )
                    if cand_word in all_words_dict:
                        return cand_word, all_words_dict
                    exact_after = [w for w in all_words_dict if len(w) == req_len and not w.upper().endswith(("ING", "INGS")) and "ING" not in w.upper() and w.upper() not in exclude_set]
                    if exact_after:
                        return random.choice(exact_after).upper(), all_words_dict

        # Fallback: exact matches first
        exact_sub = [w for w in all_words_dict if len(w) == req_len and not w.upper().endswith(("ING", "INGS")) and "ING" not in w.upper() and w.upper() not in exclude_set]
        if exact_sub:
            return random.choice(exact_sub).upper(), all_words_dict

        suitable = [w for w in all_words_dict if len(w) >= int(min_word_length or 3) and not w.upper().endswith(("ING", "INGS")) and "ING" not in w.upper() and w.upper() not in exclude_set]
        if not suitable:
            suitable = [w for w in all_words_dict if "ING" not in w.upper() and w.upper() not in exclude_set]
        if not suitable:
            suitable = list(all_words_dict.keys())
        if suitable:
            suitable.sort(key=lambda w: (abs(len(w) - req_len), -len(w)))
            return suitable[0].upper(), all_words_dict
        return (cands[0] if cands else "PLANETS"), all_words_dict

    def _ensure_dictionary_distinct_words(
        self, board, all_words_dict, dictionary, use_aw_flag, min_word_length, final_depth, depth, is_checkerboard, protected_positions=None, bonus_cell=None, difficulty="Medium"
    ):
        """Ensure CSW boards have >= 1 CSW-only word and +AW boards have >= 1 AW word on the board."""
        import random
        from word_validator import word_validator

        d_up = str(dictionary).upper()
        need_re_solve = False

        if "CSW" in d_up:
            word_validator.ensure_csw_loaded()
            csw_only_on_board = [w for w in all_words_dict if w.upper() in word_validator.csw_words and w.upper() not in word_validator.nwl_words]
            if not csw_only_on_board:
                target_len = max(int(min_word_length or 3), 4)
                csw_cands = [
                    w for w in (word_validator.csw_words - word_validator.nwl_words)
                    if target_len <= len(w) <= target_len + 1 and not w.endswith(("ING", "INGS")) and "ING" not in w and "Q" not in w
                ]
                if csw_cands:
                    chosen_csw = random.choice(csw_cands).upper()
                    emb = self._embed_bonus_word_cube(board, chosen_csw, is_checkerboard=is_checkerboard) if depth > 1 else self._embed_bonus_word(board, chosen_csw, is_checkerboard=is_checkerboard)
                    if emb:
                        need_re_solve = True

        if use_aw_flag:
            aw_on_board = [w for w in all_words_dict if w.upper() in word_validator.added_words]
            if not aw_on_board and word_validator.added_words:
                target_len = max(int(min_word_length or 3), 4)
                aw_cands = [
                    w for w in word_validator.added_words
                    if target_len <= len(w) <= target_len + 1 and not w.endswith(("ING", "INGS")) and "ING" not in w and "Q" not in w
                ]
                if aw_cands:
                    chosen_aw = random.choice(aw_cands).upper()
                    emb = self._embed_bonus_word_cube(board, chosen_aw, is_checkerboard=is_checkerboard) if depth > 1 else self._embed_bonus_word(board, chosen_aw, is_checkerboard=is_checkerboard)
                    if emb:
                        need_re_solve = True

        if need_re_solve:
            norm_d = _normalize_difficulty_base(difficulty)
            if norm_d in ["Medium", "Hard"] and self._has_ing_sequence(board, depth):
                self._guarantee_no_ing(board, depth, protected_positions=None)
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=use_aw_flag
            )
        return all_words_dict

    def generate_board(
        self, dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length=3, difficulty="Medium", is_emergency=False, timeout=None, use_added_words=None
    ):
        """
        Generate a valid board that meets word count requirements.
        Serves cached boards with pre-calculated metadata if available,
        otherwise generates synchronously and refills cache in background.
        """
        # Normalize compound dict names ('NWL + AW', 'CSW + AW') before cache key and generation
        _norm_dict = str(dictionary).upper() if isinstance(dictionary, str) else 'NWL'
        _has_aw = False
        for _sfx in ['+ AW', '+AW', '+ ADDED_WORDS', '+ADDED_WORDS']:
            if _sfx in _norm_dict:
                _norm_dict = _norm_dict.replace(_sfx, '').strip().strip('+').strip()
                _has_aw = True
                break
        if not _norm_dict or _norm_dict in ['AW', 'ADDED_WORDS', 'ALL']:
            _norm_dict = 'NWL'
            _has_aw = True
        if _norm_dict not in ['NWL', 'CSW', 'UNIQUENWL', 'UNIQUECSW']:
            _norm_dict = 'NWL'
        dictionary = _norm_dict

        if use_added_words is None:
            val_ctx = use_added_words_ctx.get()
            if val_ctx is None:
                val_ctx = False
            val_ctx = bool(val_ctx or _has_aw)
        else:
            val_ctx = bool(use_added_words or _has_aw)

        use_added_words_ctx.set(val_ctx)

        param_key_str = serialize_param_key(
            dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length, difficulty, use_added_words=val_ctx
        )

        # Try to pop a pre-generated board from the cache
        cached_res = pop_cached_board(param_key_str)
        if cached_res:
            c_b = cached_res[0]
            c_fmt = cached_res[3]
            is_3d_c = isinstance(c_b, list) and len(c_b) > 0 and isinstance(c_b[0], list) and len(c_b[0]) > 0 and isinstance(c_b[0][0], list)
            depth_c = 6 if is_3d_c else 1
            norm_d_c = _normalize_difficulty_base(difficulty)
            if not cached_mania_board_is_valid(c_b, c_fmt):
                print(f"[BoardGen] Discarding popped cached board for {param_key_str[:60]}: lacks required mania abundance ({c_fmt}).")
                cached_res = None
            elif norm_d_c in ["Medium", "Hard"] and self._has_ing_sequence(c_b, depth_c):
                print(f"[BoardGen] Discarding popped cached board for {param_key_str[:60]}: has forbidden 'ING' sequence on {norm_d_c} board.")
                cached_res = None
            else:
                refill_board_cache_bg(self, param_key_str, target_count=3)
                return cached_res

        # Fallback to synchronous generation
        res = self._generate_board_internal(
            dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length, difficulty, is_emergency, timeout, use_added_words=val_ctx
        )
        
        board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word = res
        bonus_cell = _sanitize_special_tiles_for_format(board, board_format_ret, bonus_cell)
        
        # Determine 3D vs 2D board
        is_3d = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list)
        depth = 6 if is_3d else 1
        
        achieved_diff = self.get_difficulty_label(
            ratio, 
            len(board[0]) if is_3d else len(board), 
            len(board[0][0]) if is_3d else len(board[0]), 
            dictionary, 
            depth, 
            min_word_length=min_word_length
        )
        
        normalized_diff = _normalize_difficulty_base(difficulty)
                
        if normalized_diff in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
            protected_positions = None
            if final_bonus_word:
                fb_upper = final_bonus_word.upper()
                if fb_upper in all_words_dict:
                    protected_positions = all_words_dict[fb_upper]
            
            if self._has_ing_sequence(board, depth, protected_positions=protected_positions):
                print(f"[BoardGen] 🛡️ FINAL AUDIT: Found 'ING' sequence on {achieved_diff} (target {difficulty}) board. Force breaking...")
                self._guarantee_no_ing(board, depth, protected_positions=protected_positions)
                if self._has_ing_sequence(board, depth):
                    self._guarantee_no_ing(board, depth, protected_positions=None)
                
                display_min = min_word_length
                final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
                
                all_words_dict = self._solve_board(
                    board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                )
                
                all_words = sorted(list(all_words_dict.keys()))
                ratio = self.get_uniqueness_ratio(
                    board, 
                    all_words, 
                    len(board[0]) if is_3d else len(board), 
                    len(board[0][0]) if is_3d else len(board[0]), 
                    dictionary, 
                    depth
                )
                
        # Mandatory Checkerboard safeguard audit right before returning
        needs_final_resolve = False
        if "checkerboard" in str(board_format).lower():
            from board_generator import LETTER_WEIGHTS
            if not self._is_checkerboard_layout(board):
                repaired = self._verify_checkerboard_safeguard(board, LETTER_WEIGHTS, set())
                if repaired:
                    needs_final_resolve = True
        else:
            if self._is_checkerboard_layout(board):
                if self._break_accidental_checkerboard(board):
                    needs_final_resolve = True

        # Mandatory Mania abundance verification
        bf_upper = str(board_format).strip().upper()
        if "MANIA" in bf_upper:
            parts = bf_upper.split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                m_letter = parts[0]
                is_3d_m = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
                if is_3d_m:
                    m_cnt = sum(1 for f in range(len(board)) for r in range(len(board[f])) for c in range(len(board[f][r])) if board[f][r][c] == m_letter)
                else:
                    m_cnt = sum(1 for r in range(len(board)) for c in range(len(board[r])) if board[r][c] == m_letter)
                total_cells_m = (len(board)*len(board[0])*len(board[0][0])) if is_3d_m else (len(board)*len(board[0]))
                UNCOMMON_MANIA_LETTERS = {'Q', 'Z', 'J', 'X', 'K'}
                target_ratio_m = 0.20 if m_letter in UNCOMMON_MANIA_LETTERS else 0.33
                target_m_cnt = max(2, round(total_cells_m * target_ratio_m))
                if m_cnt < target_m_cnt:
                    self._apply_mania_to_board(board, m_letter, set(), is_checkerboard=False, difficulty=difficulty, depth=depth)
                    needs_final_resolve = True

        if needs_final_resolve:
            display_min = min_word_length
            final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
            )
            all_words = sorted(list(all_words_dict.keys()))
            ratio = self.get_uniqueness_ratio(
                board, 
                all_words, 
                len(board[0]) if is_3d else len(board), 
                len(board[0][0]) if is_3d else len(board[0]), 
                dictionary, 
                depth
            )

        # STRICT COUNT & DICTIONARY ENFORCEMENT BEFORE RETURN
        try:
            min_w_req, max_w_req = self._parse_word_count_range(word_count_range)
            if val_ctx:
                min_w_req = max(300, min_w_req)
            matching_words = [w for w in all_words if len(w) >= min_word_length]
            if len(matching_words) < min_w_req:
                print(f"[BoardGen] Post-audit word count dropped to {len(matching_words)} (< {min_w_req}). Triggering rescue fill...")
                b_rows = len(board[0]) if is_3d else len(board)
                b_cols = len(board[0][0]) if is_3d else len(board[0])
                
                # Protect Mania tiles from being overwritten by rescue fill
                protected_rescue = set()
                if "MANIA" in str(board_format).upper():
                    parts_m = str(board_format).strip().upper().split()
                    if len(parts_m) >= 2 and len(parts_m[0]) == 1 and parts_m[0].isalpha():
                        m_char = parts_m[0]
                        for f_idx in range(depth):
                            for r_idx in range(b_rows):
                                for c_idx in range(b_cols):
                                    c_val = board[f_idx][r_idx][c_idx] if depth > 1 else board[r_idx][c_idx]
                                    if c_val == m_char:
                                        protected_rescue.add((f_idx, r_idx, c_idx) if depth > 1 else (r_idx, c_idx))

                board = self._perform_rescue_sweep(
                    board, b_rows, b_cols, depth, dictionary, min_word_length, min_w_req, max_w_req,
                    protected_rescue, difficulty, rescue_depth=12, is_checkerboard=("checkerboard" in str(board_format).lower()),
                    board_format=board_format, use_added_words=val_ctx
                )
                all_words_dict = self._solve_board(
                    board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                )
                all_words = sorted(list(all_words_dict.keys()))
                matching_words = [w for w in all_words if len(w) >= min_word_length]

            import word_validator
            if hasattr(word_validator, 'word_validator'):
                word_validator.word_validator.ensure_csw_loaded()
                if dictionary == 'CSW' and "checkerboard" not in str(board_format).lower():
                    csw_cnt = sum(1 for w in matching_words if word_validator.word_validator.is_csw_only(w))
                    if csw_cnt == 0:
                        print(f"[BoardGen] CSW board had 0 CSW-only words. Injecting CSW letters into board...")
                        # Embed a short CSW-only word (e.g. CWTCH or CRWTH)
                        csw_to_inject = "CWTCH" if min_word_length <= 5 else "CRWTHS"
                        for idx_c, ch in enumerate(csw_to_inject):
                            if is_3d:
                                if idx_c < len(board[0]) * len(board[0][0]):
                                    board[0][idx_c // len(board[0][0])][idx_c % len(board[0][0])] = ch
                            else:
                                if idx_c < len(board) * len(board[0]):
                                    board[idx_c // len(board[0])][idx_c % len(board[0])] = ch
                        all_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                        )
                        all_words = sorted(list(all_words_dict.keys()))

                if val_ctx and "checkerboard" not in str(board_format).lower():
                    aw_cnt = sum(1 for w in matching_words if word_validator.word_validator.is_added_word(w))
                    if aw_cnt == 0:
                        print(f"[BoardGen] +AW board had 0 Added Words. Injecting AW letters into board...")
                        aw_to_inject = "AALII" if min_word_length <= 5 else "AALIIS"
                        for idx_c, ch in enumerate(aw_to_inject):
                            if is_3d:
                                if idx_c < len(board[0]) * len(board[0][0]):
                                    board[0][idx_c // len(board[0][0])][idx_c % len(board[0][0])] = ch
                            else:
                                if idx_c < len(board) * len(board[0]):
                                    board[idx_c // len(board[0])][idx_c % len(board[0])] = ch
                        all_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                        )
                        all_words = sorted(list(all_words_dict.keys()))

            # --- FINAL MANIA GUARANTEE: Never return a Mania board that lost its required tiles ---
            if "MANIA" in str(board_format).upper():
                parts_m = str(board_format).strip().upper().split()
                if len(parts_m) >= 2 and len(parts_m[0]) == 1 and parts_m[0].isalpha():
                    m_letter = parts_m[0]
                    is_3d_m = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
                    total_cells_m = (len(board)*len(board[0])*len(board[0][0])) if is_3d_m else (len(board)*len(board[0]))
                    if is_3d_m:
                        m_cnt = sum(1 for f in range(len(board)) for r in range(len(board[f])) for c in range(len(board[f][r])) if board[f][r][c] == m_letter)
                    else:
                        m_cnt = sum(1 for r in range(len(board)) for c in range(len(board[r])) if board[r][c] == m_letter)
                    UNCOMMON_MANIA_LETTERS = {'Q', 'Z', 'J', 'X', 'K'}
                    target_ratio_m = 0.20 if m_letter in UNCOMMON_MANIA_LETTERS else 0.33
                    target_m_cnt = max(2, round(total_cells_m * target_ratio_m))
                    if m_cnt < target_m_cnt:
                        print(f"[BoardGen] Final Mania audit: board had only {m_cnt} '{m_letter}' (needed {target_m_cnt}). Re-applying abundance...")
                        self._apply_mania_to_board(board, m_letter, set(), is_checkerboard=False, difficulty=difficulty, depth=depth)
                        all_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                        )
                        all_words = sorted(list(all_words_dict.keys()))
        except Exception as _post_audit_err:
            print(f"[BoardGen] Warning in post-audit count/dict enforcement: {_post_audit_err}")

        # ABSOLUTE FINAL GATEKEEPER: Ensure no 'ING' sequence on Medium or Hard difficulty
        try:
            r_cnt_f = len(board[0]) if is_3d else len(board)
            c_cnt_f = len(board[0][0]) if is_3d else len(board[0])
            cur_achieved_diff = self.get_difficulty_label(ratio, r_cnt_f, c_cnt_f, dictionary, depth, min_word_length=min_word_length)
            cur_target_diff = _normalize_difficulty_base(difficulty)
            if cur_target_diff in ["Medium", "Hard"] or cur_achieved_diff in ["Medium", "Hard"]:
                if self._has_ing_sequence(board, depth):
                    print(f"[BoardGen] 🛡️ FINAL GATEKEEPER: Breaking unexpected 'ING' sequence on {cur_achieved_diff} (target {cur_target_diff}) board before return.")
                    m_letter_gate = None
                    if "MANIA" in str(board_format).upper():
                        parts_m = str(board_format).strip().upper().split()
                        if len(parts_m) >= 2 and len(parts_m[0]) == 1 and parts_m[0].isalpha():
                            m_letter_gate = parts_m[0]
                    self._guarantee_no_ing(board, depth, protected_positions=None, mania_letter=m_letter_gate)
                    display_min = min_word_length
                    final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                    )
                    all_words = sorted(list(all_words_dict.keys()))
                    ratio = self.get_uniqueness_ratio(board, all_words, r_cnt_f, c_cnt_f, dictionary, depth)
        except Exception as _gatekeeper_err:
            print(f"[BoardGen] Warning in final ING gatekeeper: {_gatekeeper_err}")

        # ABSOLUTE FINAL MANIA AUDIT: Guarantee required mania abundance before return
        try:
            if "MANIA" in str(board_format).upper():
                parts_m = str(board_format).strip().upper().split()
                if len(parts_m) >= 2 and len(parts_m[0]) == 1 and parts_m[0].isalpha():
                    m_letter = parts_m[0]
                    is_3d_m = isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
                    total_cells_m = (len(board)*len(board[0])*len(board[0][0])) if is_3d_m else (len(board)*len(board[0]))
                    if is_3d_m:
                        m_cnt = sum(1 for f in range(len(board)) for r in range(len(board[f])) for c in range(len(board[f][r])) if board[f][r][c] == m_letter)
                    else:
                        m_cnt = sum(1 for r in range(len(board)) for c in range(len(board[r])) if board[r][c] == m_letter)
                    UNCOMMON_MANIA_LETTERS = {'Q', 'Z', 'J', 'X', 'K'}
                    target_ratio_m = 0.20 if m_letter in UNCOMMON_MANIA_LETTERS else 0.33
                    target_m_cnt = max(2, round(total_cells_m * target_ratio_m))
                    if m_cnt < target_m_cnt:
                        print(f"[BoardGen] Absolute Final Mania audit: board had only {m_cnt} '{m_letter}' (needed {target_m_cnt}). Re-applying abundance...")
                        self._apply_mania_to_board(board, m_letter, set(), is_checkerboard=False, difficulty=difficulty, depth=depth)
                        all_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=15.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                        )
                        all_words = sorted(list(all_words_dict.keys()))
        except Exception as _m_audit_err:
            print(f"[BoardGen] Warning in absolute final Mania audit: {_m_audit_err}")

        # ABSOLUTE FINAL WORD COUNT ENFORCEMENT
        try:
            if word_count_range:
                min_w_req, max_w_req = self._parse_word_count_range(word_count_range)
                if val_ctx:
                    min_w_req = max(300, min_w_req)
                matching_words = [w for w in all_words if len(w) >= min_word_length]
                if len(matching_words) < min_w_req:
                    print(f"[BoardGen] Absolute final word count dropped to {len(matching_words)} (< {min_w_req}). Triggering rescue fill...")
                    b_rows = len(board[0]) if is_3d else len(board)
                    b_cols = len(board[0][0]) if is_3d else len(board[0])
                    protected_rescue = set()
                    board = self._perform_rescue_sweep(
                        board, b_rows, b_cols, depth, dictionary, min_word_length, min_w_req, max_w_req,
                        protected_rescue, difficulty, rescue_depth=12, is_checkerboard=("checkerboard" in str(board_format).lower()),
                        board_format=board_format, use_added_words=val_ctx
                    )
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=25, store_paths=True, timeout=5.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                    )
                    all_words = sorted(list(all_words_dict.keys()))
        except Exception as _final_wc_err:
            print(f"[BoardGen] Warning in absolute final word count enforcement: {_final_wc_err}")

        # ABSOLUTE FINAL CHECKERBOARD GATEKEEPER
        try:
            if "checkerboard" in str(board_format).lower():
                from board_generator import LETTER_WEIGHTS
                if not self._is_checkerboard_layout(board):
                    print(f"[BoardGen] 🛡️ FINAL GATEKEEPER: Repairing broken checkerboard alternation before return.")
                    self._verify_checkerboard_safeguard(board, LETTER_WEIGHTS, set())
                    final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=5.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                    )
                    all_words = sorted(list(all_words_dict.keys()))
                    ratio = self.get_uniqueness_ratio(board, all_words, len(board[0]) if is_3d else len(board), len(board[0][0]) if is_3d else len(board[0]), dictionary, depth)
            else:
                if self._is_checkerboard_layout(board):
                    self._break_accidental_checkerboard(board)
                    final_depth = 25 if (not is_3d and len(board)*len(board[0]) <= 16) else 14
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=5.0, bonus_cell=bonus_cell, use_added_words=val_ctx
                    )
                    all_words = sorted(list(all_words_dict.keys()))
                    ratio = self.get_uniqueness_ratio(board, all_words, len(board[0]) if is_3d else len(board), len(board[0][0]) if is_3d else len(board[0]), dictionary, depth)
        except Exception as _final_chk_err:
            print(f"[BoardGen] Warning in absolute final checkerboard gatekeeper: {_final_chk_err}")

        # Trigger background refill to populate the cache up to 3
        refill_board_cache_bg(self, param_key_str, target_count=3)
        
        return (board, all_words, bonus_cell, board_format_ret, all_words_dict, ratio, final_bonus_word)


    def _generate_board_internal(
        self, dimensions, bonus_word, word_count_range, dictionary, board_format, min_word_length=3, difficulty="Medium", is_emergency=False, timeout=None, use_added_words=None, mark_used=True
    ):
        if isinstance(dimensions, (tuple, list)):
            if len(dimensions) == 3:
                dimensions = f"{dimensions[0]}x{dimensions[1]}x{dimensions[2]}"
            else:
                dimensions = f"{dimensions[0]}x{dimensions[1]}"
        elif dimensions:
            dimensions = str(dimensions)

        bonus_cell = None
        original_dict_name = str(dictionary).upper() if isinstance(dictionary, str) else ""

        # --- NORMALIZE compound dictionary names ('NWL + AW', 'CSW + AW') ---
        # The spinner produces display strings like 'NWL + AW' or 'CSW + AW'.
        # Internally we must strip the ' + AW' suffix and set use_aw_flag=True.
        base_dict_name = original_dict_name
        has_aw_suffix = False
        for _aw_suffix in ['+ AW', '+AW', '+ ADDED_WORDS', '+ADDED_WORDS']:
            if _aw_suffix in original_dict_name:
                base_dict_name = original_dict_name.replace(_aw_suffix, '').strip().strip('+').strip()
                has_aw_suffix = True
                break
        if not base_dict_name or base_dict_name in ['AW', 'ADDED_WORDS', 'ALL']:
            base_dict_name = 'NWL' if not has_aw_suffix else 'NWL'
        # Use base_dict_name for all internal calls (NWL or CSW)
        dictionary = base_dict_name if base_dict_name in ['NWL', 'CSW', 'UNIQUENWL', 'UNIQUECSW'] else base_dict_name

        if min_word_length is None:
            min_word_length = 3
        else:
            try:
                min_word_length = int(min_word_length)
            except:
                min_word_length = 3

        # Set use_aw_flag
        if use_added_words is None:
            use_aw_flag = has_aw_suffix  # Start from compound-name detection
            if original_dict_name in ['AW', 'ADDED_WORDS', 'ALL']:
                use_aw_flag = True
            if use_added_words_ctx.get() is True:
                use_aw_flag = True
        else:
            use_aw_flag = use_added_words or has_aw_suffix

        # Set context var for added words
        use_added_words_ctx.set(use_aw_flag)

        # FOR UNCONDITIONAL UNIQUENESS: Re-seed random from system randomness
        # This breaks any process-level determinism from forks/seeds
        import random
        random.seed()
        
        # Normalize and strip difficulty of any percent suffix (e.g., "Medium (39%)" -> "Medium")
        difficulty = str(difficulty).split()[0].strip()
        if difficulty not in ["Easy", "Medium", "Hard"]:
            if "easy" in difficulty.lower() or "beginner" in difficulty.lower():
                difficulty = "Easy"
            elif "hard" in difficulty.lower() or "expert" in difficulty.lower() or "difficult" in difficulty.lower():
                difficulty = "Hard"
            else:
                difficulty = "Medium"
        # Ensure Mania has a valid single-letter prefix
        original_has_specific_mania = False
        if "mania" in str(board_format).lower():
            parts = str(board_format).strip().split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                original_has_specific_mania = True
            # If it doesn't have a single-letter prefix
            else:
                if random.random() < 0.33:
                    mania_letter = random.choice('AEIOU')
                else:
                    mania_letter = random.choice('BCDFGHJKLMNPQRSTVWXYZ')
                board_format = f"{mania_letter} Mania"
                print(f"[BoardGen] Normalized naked Mania format to '{board_format}'")

        # USER REQUEST: Parse word count range from spinner instead of hardcoding
        min_words, max_words = self._parse_word_count_range(word_count_range)
        is_any_aw = use_aw_flag or has_aw_suffix or (original_dict_name in ["AW", "ADDED_WORDS", "ALL"]) or ("+ AW" in original_dict_name) or ("+AW" in original_dict_name)
        if is_any_aw:
            if min_words < 300 or str(word_count_range).strip() in ['50-100', '100-200', '200-300']:
                parts = dimensions.split("x")
                rows_cols = (int(parts[1]) * int(parts[2])) if len(parts) == 3 else (int(parts[0]) * int(parts[1]))
                if rows_cols <= 24:
                    min_words, max_words = 300, 400
                else:
                    min_words, max_words = 500, 99999
                word_count_range = f"{min_words}-{max_words}" if max_words < 99999 else "500+"
                print(f"[BoardGen] + AW Dictionary ({original_dict_name}): Force clamped target range to {word_count_range} words.")
        target_min_words, target_max_words = min_words, max_words
        
        # 1. Dimension Parsing
        if dimensions == "3x3x3":
            depth, rows, cols = 6, 3, 3
        else:
            parts = dimensions.split("x")
            depth, rows, cols = (map(int, parts) if len(parts) == 3 else (1, int(parts[0]), int(parts[1])))
        
        num_tiles = rows * cols * depth

        # Strict physical feasibility clamping for small boards
        if num_tiles <= 16:
            if is_any_aw:
                if min_word_length > 4:
                    min_word_length = 4  # 5L cannot physically reach 300 words on 4x4
                if min_words < 300 or word_count_range in ['50-100', '100-200', '200-300']:
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
                    target_min_words, target_max_words = min_words, max_words
            else:
                if min_word_length >= 4:
                    if min_words > 100 or word_count_range in ['200-300', '300-400', '400-500', '500+']:
                        min_words, max_words = (100, 199)
                        word_count_range = "100-200"
                        target_min_words, target_max_words = min_words, max_words
                else:  # min_word_length == 3
                    if min_words > 300 or word_count_range in ['400-500', '500+']:
                        min_words, max_words = (300, 399)
                        word_count_range = "300-400"
                        target_min_words, target_max_words = min_words, max_words
        elif num_tiles <= 24:
            if is_any_aw:
                if min_word_length > 5:
                    min_word_length = 5
                if min_words < 300 or word_count_range in ['50-100', '100-200', '200-300']:
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
                    target_min_words, target_max_words = min_words, max_words
            else:
                if min_word_length >= 5:
                    if min_words > 200 or word_count_range in ['300-400', '400-500', '500+']:
                        min_words, max_words = (200, 299)
                        word_count_range = "200-300"
                        target_min_words, target_max_words = min_words, max_words
                elif min_words > 400 or max_words > 499 or word_count_range == '500+':
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
                    target_min_words, target_max_words = min_words, max_words

        print(f"[BoardGen] generate_board called for {dimensions} | Range: {word_count_range} ({min_words}-{max_words}) | MinLen: {min_word_length}L")
        
        # (Special procedure for large boards removed per user request to use standard algorithm)
        
        # 2. Setup Loop
        start_time = time.time()
        # User Request: Keep generating until it falls within range.
        # We give a generous timeout for the "Ironclad" guarantee.
        # IO Optimization timeout: 4x4 boards need more time for high-density targets (100+)
        # USER MANDATE: Do not distribute until criteria is met. We increase timeout and attempts.
        if timeout is None:
            timeout = 5.0 if is_emergency else 15.0
        _BOARD_GEN_TLS.deadline = start_time + float(timeout)
        attempts = 0
        
        # For Equality Freq format, track the best board found in case of fallback
        best_equality_board = None
        best_equality_distance = float('inf')
        best_equality_words_dict = None
        best_equality_embedded_path = None
        
        # Track the best-effort board layout closest to the target word count range
        best_board_data = None
        best_distance = float('inf')

        while time.time() - start_time < timeout:
            attempts += 1
            if attempts > 1:
                time.sleep(0.005)  # Micro-yield to prevent pinning CPU at 100% during retry loop
            
            # Strict range compliance: Never relax target bounds below requested floor or above ceiling
            min_words, max_words = target_min_words, target_max_words
            
            print(f"[BoardGen] COMPLIANCE ATTEMPT {attempts} (Target: {min_words}-{max_words}, MinLen: {min_word_length})")

            # Resolve current active mania letter
            self.active_mania_letter = None
            if "mania" in str(board_format).lower():
                parts = str(board_format).strip().split()
                if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                    self.active_mania_letter = parts[0].upper()

            # If we are in Mania format and failing to find a compliant board,
            # dynamically rotate the mania letter to a different one to aid compliance (unless it is a specific letter mania!)
            if "mania" in str(board_format).lower() and attempts > 3 and not original_has_specific_mania:
                if random.random() < 0.33:
                    mania_letter = random.choice('AEIOU')
                else:
                    mania_letter = random.choice('BCDFGHJKLMNPQRSTVWXYZ')
                board_format = f"{mania_letter} Mania"
                self.active_mania_letter = mania_letter.upper()
                print(f"[BoardGen] Rotated Mania letter to '{mania_letter}' on attempt {attempts} to find compliant board.")
            
            # --- STRATEGY SELECTION ---
            # USER REQUEST: Use Word Soup for everything, removing the slow brute-force block for 500+ density
            pass

            # --- BOARD CREATION ---
            safe_format = str(board_format or "").lower()
            is_checkerboard = "checkerboard" in safe_format

            # Standard Strategies
            if "equality freq" in safe_format:
                strategy = "None"
            elif num_tiles >= 24 and depth == 1 and "either/or" not in safe_format:
                strategy = "WordSoup"
            else:
                strategy = "StepwiseOptimization" if (num_tiles >= 24 or difficulty in ["Easy", "Medium", "Hard"]) else "HighDensity"
            
            # Weighted frequencies for density
            # If target difficulty is Easy, we want natural/friendly frequencies, NOT super dense or rare letters!
            if "equality freq" in safe_format:
                weights = LETTER_FREQ_EQUALITY
            elif difficulty == "Easy":
                # For Easy boards, prioritize density if AW is active and min length is high (>= 5L) to guarantee >= 300 words
                if use_aw_flag and min_word_length >= 5:
                    weights = LETTER_FREQ_SUPER_DENSITY
                else:
                    weights = LETTER_FREQ_EASY if (min_words >= 300 or attempts > 3) else LETTER_FREQ_USER
            else:
                # For Medium/Hard boards:
                # ONLY use Super Density if word count target is high (>= 200) OR board size is extremely small (<= 16) and min_word_length is high
                is_super_dense = (min_words >= 200 or (min_word_length >= 4 and rows*cols <= 16))
                
                # If target is lower (like 50-100 or 100-200), let letters occur naturally with LETTER_FREQ_USER!
                # Only use LETTER_FREQ_EASY if target is >= 200 or we are struggling (attempts > 3)
                if is_super_dense:
                    weights = LETTER_FREQ_SUPER_DENSITY
                else:
                    weights = LETTER_FREQ_EASY if (min_words >= 200 or attempts > 3) else LETTER_FREQ_USER
            if "equality freq" in safe_format:
                if depth > 1:
                    board = [
                        [[random.choices(self.letters, weights=weights, k=1)[0] for _ in range(cols)] for _ in range(rows)]
                        for _ in range(depth)
                    ]
                else:
                    board = [
                        [random.choices(self.letters, weights=weights, k=1)[0] for _ in range(cols)]
                        for _ in range(rows)
                    ]
            elif is_checkerboard:
                if strategy == "WordSoup":
                    board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, is_checkerboard=True, use_added_words=use_aw_flag)
                else:
                    board = self._create_checkerboard(rows, cols, weights, depth=depth, difficulty=difficulty)
            elif "either/or" in safe_format:
                # Support Either/Or tiles (e.g. A/B) by creating a normal board first
                board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, use_added_words=use_aw_flag)
            else:
                board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, use_added_words=use_aw_flag)

            # UNIVERSAL LIMIT: Defend against "loads and loads of A's" across all board sizes (both 2D and 3D)
            flat_letters = []
            if depth > 1:
                for f in range(depth):
                    for r in range(rows):
                        for c in range(cols):
                            cell = str(board[f][r][c])
                            flat_letters.extend(cell.split('/'))
            else:
                for r in range(rows):
                    for c in range(cols):
                        cell = str(board[r][c])
                        flat_letters.extend(cell.split('/'))
            
            a_count = sum(1 for char in flat_letters if char == 'A')
            num_cells = rows * cols * depth
            
            if num_cells <= 16:
                max_as = 3
            elif num_cells <= 25:
                max_as = 4
            elif num_cells <= 35:
                max_as = 5
            elif num_cells <= 48:
                max_as = 6
            else:
                max_as = max(7, int(num_cells * 0.13))
                
            if a_count > max_as:
                print(f"[BoardGen] ATTEMPT {attempts}: Too many A's on board ({a_count} > {max_as} for size {rows}x{cols}x{depth}). Retrying...")
                continue
            
            # --- BONUS WORD EMBEDDING ---
            embedded_path = None
            if bonus_word:
                if depth > 1:
                    embedded_path = self._embed_bonus_word_cube(board, bonus_word, is_checkerboard=is_checkerboard)
                else:
                    embedded_path = self._embed_bonus_word(board, bonus_word, is_checkerboard=is_checkerboard)
                
                if not embedded_path:
                    # If embedding fails, we retry the whole board attempt
                    print(f"[BoardGen] ATTEMPT {attempts}: Failed to embed bonus word '{bonus_word}'. Retrying...")
                    continue
                
                # Removed early sanitize (moved to end of attempt to catch optimization/sweeps)
            else:
                pass

            # --- FIND AND PROTECT CUSTOM ADDED WORDS ---
            # NOTE: We no longer protect accidental custom added words, as the massive 500k AW dictionary
            # would cause almost every cell to be locked, preventing sweeps/Mania/EitherOr from modifying letters.
            aw_cells = set()

            all_excluded = set()
            if embedded_path:
                all_excluded.update(embedded_path)
            if aw_cells:
                all_excluded.update(aw_cells)
            special_cells = []
            
            if "either/or" in board_format.lower():
                # Pick Either/Or tile coordinates
                protected = set(embedded_path) if embedded_path else set()
                selectable_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in protected]
                eo_cell = random.choice(selectable_cells) if selectable_cells else (0, 0)
                special_cells.append(eo_cell)
                all_excluded.add(eo_cell)
                print(f"[BoardGen] Selected and protected Either/Or coordinate: {eo_cell}")

            if "mania" in board_format.lower():
                mania_letter = board_format.split()[0].upper()
                self._apply_mania_to_board(board, mania_letter, all_excluded, is_checkerboard=is_checkerboard, difficulty=difficulty, depth=depth)
                # Add mania cells to excluded to protect them from optimization
                for f in range(depth):
                    for r in range(rows):
                        for c in range(cols):
                            cell = board[f][r][c] if depth > 1 else board[r][c]
                            if cell == mania_letter: all_excluded.add((f, r, c) if depth > 1 else (r, c))

            # --- OPTIMIZATION ---
            if "equality freq" in safe_format:
                pass
            elif strategy == "StepwiseOptimization":
                # Stage 1: Base Board (Targeting 150 for safety margin)
                # USER REQUEST: Even if we use "Easy" weights for speed, we MUST respect forbidden sequences 
                # if the target difficulty is Medium or Hard.
                board = self._create_2000plus_board(
                    rows, cols, dictionary, is_checkerboard, board, all_excluded, "Density",
                    min_word_length, max_words, min_words, 0, 1, depth=depth, difficulty=difficulty, weights=weights,
                    board_format=safe_format, use_added_words=use_aw_flag
                )
                # Stage 2: IO and B Uniqueness
                # To prevent timeouts on retries, only optimize uniqueness on the first attempt
                # and if we have ample time remaining.
                time_rem = timeout - (time.time() - start_time)
                min_time_needed = 0.5
                if time_rem >= min_time_needed:
                    board = self._apply_io_b_uniqueness_optimization(
                        board, rows, cols, dictionary, all_excluded, min_word_length, depth=depth, difficulty=difficulty, max_words=max_words, is_checkerboard=is_checkerboard, min_words=min_words, use_added_words=use_aw_flag
                    )
                else:
                    print(f"[BoardGen] Skipping Stage 2 Uniqueness Optimization (attempts={attempts}, time_rem={time_rem:.1f}s)")
            elif strategy == "WordSoup":
                # Do NOT optimize Word Soup boards with common letter Density sweeps!
                # This preserves all embedded unique words and thematic structure intact.
                pass
            else:
                board = self._create_2000plus_board(
                    rows, cols, dictionary, is_checkerboard, board, all_excluded, "Density",
                    min_word_length, max_words, min_words, 0, 1, depth=depth, difficulty=difficulty, weights=weights,
                    board_format=safe_format, use_added_words=use_aw_flag
                )

            # --- SANITIZE RARE LETTERS & ABUNDANCES BEFORE PUSH-PULL ---
            if "equality freq" not in safe_format:
                combined_protected = set(embedded_path or []) | set(all_excluded or [])
                self._sanitize_rare_letters(board, depth, protected_positions=combined_protected, is_checkerboard=is_checkerboard, difficulty=difficulty, board_format=board_format, mania_letter=self.active_mania_letter)
                self._sanitize_letter_abundances(board, depth, board_format=board_format, protected_positions=combined_protected, is_checkerboard=is_checkerboard)
                if difficulty in ["Medium", "Hard"]:
                    self._sanitize_forbidden_sequences(board, depth, protected_positions=combined_protected, is_checkerboard=is_checkerboard)

            # --- SOLVE FOR INITIAL COUNT ---
            # PERFORMANCE: For Large/3D grids in emergency mode, depth 12 is enough to be rapid (Zero Wait)
            if is_emergency and rows * cols >= 35:
                final_depth = 12
            else:
                final_depth = 25 if rows * cols <= 16 else 14

            # Full merged solve (base + AW when use_aw_flag=True) — the total count
            # is what the user sees and must match the spinner-specified range.
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=False, timeout=30.0, use_added_words=use_aw_flag
            )
            count = len(all_words_dict)
            print(f"[BoardGen] ATTEMPT {attempts} PRE-SWEEP: Count={count} Target={min_words}-{max_words}")

            # Accept in emergency mode if count is within target range or at least 50% of min_words
            # CRITICAL: Added Words (+ AW) games strictly require at least 300 words (300-400, 400-500, 500+)
            if use_aw_flag:
                min_acceptable_emergency = max(300, min_words)
            else:
                min_acceptable_emergency = max(30, int(min_words * 0.5)) if min_words > 0 else 30
            if is_emergency and count >= min_acceptable_emergency and (count <= max_words or max_words >= 500):
                print(f"[BoardGen] EMERGENCY FAST-ACCEPT: Count={count} >= {min_acceptable_emergency}. Accepting board immediately in attempt {attempts}!")
                break

            # --- DYNAMIC CORRECTION (Push-Pull) ---
            if count < min_words:
                # SPARSE: Add letters to increase count
                board = self._perform_rescue_sweep(board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, all_excluded, difficulty, rescue_depth=final_depth, protected_path=embedded_path, is_checkerboard=is_checkerboard, board_format=board_format, use_added_words=use_aw_flag)
            elif count > max_words:
                # OVER-DENSE: Remove letters to decrease count
                board = self._perform_decimation_sweep(board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, all_excluded, difficulty, rescue_depth=final_depth, protected_path=embedded_path, is_checkerboard=is_checkerboard, board_format=board_format, use_added_words=use_aw_flag)

            # --- FINAL CONFORMANCE DOUBLE-CHECK ---
            if "equality freq" not in safe_format:
                combined_protected = set(embedded_path or []) | set(all_excluded or [])
                self._sanitize_rare_letters(board, depth, protected_positions=combined_protected, is_checkerboard=is_checkerboard, difficulty=difficulty, board_format=board_format, mania_letter=self.active_mania_letter)
                self._sanitize_letter_abundances(board, depth, board_format=board_format, protected_positions=combined_protected, is_checkerboard=is_checkerboard)
                if difficulty in ["Medium", "Hard"]:
                    self._sanitize_forbidden_sequences(board, depth, protected_positions=combined_protected, is_checkerboard=is_checkerboard)

            # Final check to ensure the board strictly alternates C/V in checkerboard mode
            if is_checkerboard:
                self._verify_checkerboard_safeguard(board, weights, set(embedded_path) if embedded_path else set())
            else:
                self._break_accidental_checkerboard(board, depth, protected_positions=embedded_path)

            # --- FINAL A'S SANITIZATION FOR LARGE BOARDS ---
            if rows * cols >= 35 and depth == 1:
                max_as = 9 if rows * cols >= 48 else 7
                
                # Find all positions of 'A'
                a_positions = []
                for r in range(rows):
                    for c in range(cols):
                        if board[r][c] == 'A':
                            a_positions.append((r, c))
                
                if len(a_positions) > max_as:
                    print(f"[BoardGen] Excess A's detected after optimization ({len(a_positions)} > {max_as}). Sanitizing...")
                    random.shuffle(a_positions)
                    protected = set(embedded_path) if embedded_path else set()
                    
                    for r, c in a_positions[:]:
                        if len(a_positions) <= max_as:
                            break
                        if (r, c) in protected:
                            continue
                            
                        # Replace with another vowel to maintain checkerboard or vowel status
                        replacements = ["E", "O", "I"]
                        board[r][c] = random.choice(replacements)
                        a_positions.remove((r, c))
                        print(f"[BoardGen] Replaced excess 'A' at ({r}, {c}) with '{board[r][c]}'")

            # --- APPLY SPECIAL TILES (Either/Or slash format) AFTER ALL BOARD MANIPULATIONS ---
            if "either/or" in board_format.lower():
                ambiguity_resolved = False
                protected = set()
                if embedded_path:
                    for cell in embedded_path:
                        if isinstance(cell, (list, tuple)):
                            protected.add(tuple(cell))
                
                # Support 3D Either/Or
                if depth > 1:
                    candidate_cells = [(f, r, c) for f in range(depth) for r in range(rows) for c in range(cols) if (f, r, c) not in protected]
                else:
                    candidate_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in protected]
                random.shuffle(candidate_cells)
                
                # Sort candidates so center cells are tried first — they have more neighbors
                # so more words will pass through the Either/Or tile.
                center_r, center_c = rows / 2.0 - 0.5, cols / 2.0 - 0.5
                if depth > 1:
                    candidate_cells.sort(key=lambda cell: abs(cell[1] - center_r) + abs(cell[2] - center_c))
                else:
                    candidate_cells.sort(key=lambda cell: abs(cell[0] - center_r) + abs(cell[1] - center_c))

                import time as _time
                _eo_deadline = _time.time() + 3.0  # Hard 3-second limit on the whole E/O search

                best_eo_candidate = None
                best_eo_balance = -1.0

                for cell in candidate_cells[:30]:
                    if _time.time() > _eo_deadline:
                        print(f"[BoardGen] Either/Or deadline reached — using last valid board")
                        break
                    if depth > 1:
                        f, r, c = cell
                        orig = board[f][r][c]
                    else:
                        r, c = cell
                        f = 0
                        orig = board[r][c]
                        
                    if '/' in str(orig): continue
                    
                    # ENFORCE: one letter must be a vowel, the other a consonant.
                    # This ensures the tile is useful in more word contexts.
                    orig_is_vowel = self._is_vowel(orig)
                    if orig_is_vowel:
                        # orig is vowel → partner must be a consonant
                        partner_pool = [l for l in self.letters if not self._is_vowel(l)]
                    else:
                        # orig is consonant → partner must be a vowel
                        partner_pool = [l for l in self.letters if self._is_vowel(l)]
                    partner_weights = [weights[self.letters.index(l)] for l in partner_pool]
                    # Cap at 8 samples to avoid expensive DFS explosion
                    k = min(8, len(partner_pool))
                    weighted_partners = random.choices(partner_pool, weights=partner_weights, k=k)
                    # Deduplicate while preserving weighted priority order
                    seen = set(); sampled_others = [x for x in weighted_partners if not (x in seen or seen.add(x))]
                    
                    found_valid = False
                    for other in sampled_others:
                        if _time.time() > _eo_deadline:
                            break
                        # Prevent creating forbidden sequence on Medium/Hard
                        if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, other, r, c, f, depth=depth):
                            continue
                        
                        val = f"{sorted([orig, other])[0]}/{sorted([orig, other])[1]}"
                        if depth > 1:
                            board[f][r][c] = val
                        else:
                            board[r][c] = val
                        
                        if not self._has_either_or_ambiguity(board, dictionary, use_added_words=use_aw_flag):
                            # Solve board to check word ratio using Either/Or tile
                            temp_words = self._solve_board(
                                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=1.0, use_added_words=use_aw_flag
                            )
                            if temp_words:
                                l1, l2 = val.split('/')
                                l1, l2 = l1.upper(), l2.upper()
                                words_using_l1 = 0
                                words_using_l2 = 0
                                is_3d = len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list)
                                for w, path in temp_words.items():
                                    if cell in path:
                                        used_letter = None
                                        char_idx = 0
                                        for node in path:
                                            if is_3d:
                                                nf_n, nr_n, nc_n = node
                                                cell_val = str(board[nf_n][nr_n][nc_n]).upper()
                                            else:
                                                nr_n, nc_n = node
                                                cell_val = str(board[nr_n][nc_n]).upper()
                                            
                                            letters = cell_val.split('/') if '/' in cell_val else [cell_val]
                                            consumed = 0
                                            matched = None
                                            for letter in letters:
                                                expanded = 'QU' if letter == 'Q' else letter
                                                if w.upper().startswith(expanded, char_idx):
                                                    consumed = len(expanded)
                                                    matched = letter
                                                    break
                                            
                                            if node == cell:
                                                used_letter = matched
                                                break
                                            
                                            if consumed > 0:
                                                char_idx += consumed
                                            else:
                                                char_idx += 1
                                        
                                        if used_letter == l1:
                                            words_using_l1 += 1
                                        elif used_letter == l2:
                                            words_using_l2 += 1
                                
                                total_words_count = len(temp_words)
                                ratio_l1 = words_using_l1 / total_words_count if total_words_count > 0 else 0
                                ratio_l2 = words_using_l2 / total_words_count if total_words_count > 0 else 0
                                eo_ratio = (words_using_l1 + words_using_l2) / total_words_count if total_words_count > 0 else 0
                            else:
                                ratio_l1 = 0
                                ratio_l2 = 0
                                eo_ratio = 0
                                words_using_l1 = 0
                                words_using_l2 = 0
                            
                            balance_score = min(ratio_l1, ratio_l2)
                            print(f"[BoardGen] Tried Either/Or {val} at cell {cell}: {words_using_l1} words ({ratio_l1:.2%}) use {l1}, {words_using_l2} words ({ratio_l2:.2%}) use {l2}. Total: {eo_ratio:.2%}. Balance score: {balance_score:.2%}")
                            
                            # A perfect candidate has at least 10% of all words using L1 and 10% using L2
                            if balance_score >= 0.10:
                                print(f"[BoardGen] * Perfect Either/Or candidate found at {cell} with balance score {balance_score:.2%}. Accepting immediately.")
                                best_eo_candidate = (cell, val, balance_score)
                                ambiguity_resolved = True
                                found_valid = True
                                break
                            
                            if balance_score > best_eo_balance:
                                best_eo_balance = balance_score
                                best_eo_candidate = (cell, val, balance_score)
                                
                        # Revert if not perfect
                        if depth > 1:
                            board[f][r][c] = orig
                        else:
                            board[r][c] = orig
                            
                    if found_valid:
                        break
                
                if not ambiguity_resolved and best_eo_candidate:
                    # Apply the best candidate found
                    cell, val, balance_score = best_eo_candidate
                    if depth > 1:
                        board[cell[0]][cell[1]][cell[2]] = val
                    else:
                        board[cell[0]][cell[1]] = val
                    print(f"[BoardGen] * Selected best Either/Or candidate at {cell} with dual-letters {val} (balance score: {balance_score:.2%})")
                    ambiguity_resolved = True

                if not ambiguity_resolved:
                    protected = set(embedded_path) if embedded_path else set()
                    center_candidates = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in protected]
                    if center_candidates:
                        c_cell = center_candidates[0]
                        orig_char = str(board[c_cell[0]][c_cell[1]]).upper()
                        partner_char = 'E' if not self._is_vowel(orig_char) else 'S'
                        val = f"{sorted([orig_char, partner_char])[0]}/{sorted([orig_char, partner_char])[1]}"
                        board[c_cell[0]][c_cell[1]] = val
                        ambiguity_resolved = True
                    else:
                        print(f"[BoardGen] ATTEMPT {attempts}: Either/Or board has ambiguity across all tested combinations. Retrying...")
                        continue

            # Re-solve after sweeps and sanitization for final confirmation
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=False, timeout=30.0, use_added_words=use_aw_flag
            )
            count = len(all_words_dict)
            print(f"[BoardGen] ATTEMPT {attempts} POST-SWEEP VERIFICATION: Count={count} Target={min_words}-{max_words} MinLen={min_word_length}L")
            
            if "equality freq" in safe_format:
                dist = 0
                if count < min_words:
                    dist = min_words - count
                elif count > max_words:
                    dist = count - max_words
                
                if dist < best_equality_distance:
                    best_equality_distance = dist
                    best_equality_board = board
                    best_equality_words_dict = all_words_dict
                    best_equality_embedded_path = embedded_path
                
                time_elapsed = time.time() - start_time
                should_exit = (dist == 0) or (attempts >= 250) or (time_elapsed >= max(1.0, (timeout or 5.0) - 0.5))
                
                if should_exit:
                    if dist > 0:
                        print(f"[BoardGen] Equality Freq fallback: returning best board with count {len(best_equality_words_dict)} (distance {best_equality_distance}) after {attempts} attempts / {time_elapsed:.2f}s")
                        board = best_equality_board
                        embedded_path = best_equality_embedded_path
                        if is_any_aw and (not best_equality_words_dict or len(best_equality_words_dict) < 300):
                            print(f"[BoardGen] Equality Freq + AW fell below 300 words ({len(best_equality_words_dict) if best_equality_words_dict else 0}). Performing rescue sweep to enforce >= 300 words...")
                            board = self._perform_rescue_sweep(
                                board, rows, cols, depth, dictionary, min_word_length, 300, max_words,
                                set(), difficulty, protected_path=embedded_path, board_format=safe_format, use_added_words=True
                            )
                    
                    self._break_accidental_checkerboard(board, depth, protected_positions=embedded_path)
                    
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=30.0, use_added_words=use_aw_flag
                    )
                    all_words_dict = self._ensure_dictionary_distinct_words(
                        board, all_words_dict, dictionary, use_aw_flag, min_word_length, final_depth, depth, is_checkerboard, protected_positions=embedded_path, bonus_cell=None, difficulty=difficulty
                    )
                    actual_bonus, all_words_dict = self._ensure_exact_bonus_word(
                        board, all_words_dict, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_aw_flag, bonus_cell=None, difficulty=difficulty
                    )
                    bonus_cell = None
                    
                    ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
                    achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                    if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                        self._guarantee_no_ing(board, depth, protected_positions=embedded_path)
                        if self._has_ing_sequence(board, depth):
                            self._guarantee_no_ing(board, depth, protected_positions=None)
                        all_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=15.0, use_added_words=use_aw_flag
                        )
                        ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
                        
                    bonus_cell = _sanitize_special_tiles_for_format(board, board_format, bonus_cell)
                    board_hash = get_board_hash(board)
                    if mark_used and not mark_board_hash_used(board_hash):
                        print(f"[BoardGen] Race condition: Equality Freq fallback board hash {board_hash} was already used. Retrying...")
                        continue
                    return (
                        board,
                        sorted(list(all_words_dict.keys())),
                        bonus_cell,
                        board_format,
                        all_words_dict,
                        ratio,
                        actual_bonus.upper() if actual_bonus else None
                    )
                else:
                    continue
            
            if min_words <= count <= max_words:
                # USER REQUEST: Enforce uniqueness ratio match for the selected difficulty.
                ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
                min_ratio, max_ratio = self._get_uniqueness_range(difficulty, rows, cols, dictionary, depth, min_word_length=min_word_length)
                
                if ratio > max_ratio and difficulty == "Easy":
                    print(f"[BoardGen] ATTEMPT {attempts}: Easy board ratio {ratio:.2f} exceeds max {max_ratio:.2f}. Running targeted uniqueness sanitizer...")
                    board, all_words_dict, ratio = self._sanitize_uniqueness(board, depth, dictionary, min_word_length, max_ratio, rows, cols, min_words=min_words, max_words=max_words)
                    count = len(all_words_dict)
                elif ratio < min_ratio and difficulty in ["Medium", "Hard"]:
                    print(f"[BoardGen] ATTEMPT {attempts}: {difficulty} board ratio {ratio:.2f} is below min {min_ratio:.2f}. Running targeted uniqueness booster...")
                    board, all_words_dict, ratio = self._boost_uniqueness(board, depth, dictionary, min_word_length, min_ratio, rows, cols, min_words=min_words)
                    count = len(all_words_dict)
                    
                # Detect compound AW dict names like 'NWL + AW' and 'CSW + AW'
                dict_name_upper = str(dictionary).upper()
                is_aw_effective = (
                    dict_name_upper in ['AW', 'ADDED_WORDS', 'ALL']
                    or use_aw_flag
                    or '+ AW' in dict_name_upper
                    or '+AW' in dict_name_upper
                )
                matching_min_cnt = sum(1 for w in all_words_dict if len(w) == min_word_length)
                if matching_min_cnt < 3:
                    print(f"[BoardGen] ATTEMPT {attempts}: Board has only {matching_min_cnt} words of length {min_word_length} (needed >= 3). Retrying...")
                    continue

                if is_aw_effective:
                    # AW rounds prioritize high word counts (300-400+) and density; bypass uniqueness checks
                    is_compliant = (min_words <= count <= max_words) and (count >= 300)
                else:
                    max_strict = 15 if (min_word_length and int(min_word_length) >= 6) else 40
                    if attempts > max_strict:
                        # Prioritize word count range compliance over exact uniqueness range targets if we are struggling
                        is_compliant = (min_words <= count <= max_words)
                    else:
                        is_compliant = (min_ratio <= ratio <= max_ratio) and (min_words <= count <= max_words)

                max_strict_attempts = 1000
                if attempts <= max_strict_attempts and (time.time() - start_time < timeout - 1.5):
                    if not is_compliant:
                        print(f"[BoardGen] ATTEMPT {attempts}: Board uniqueness ratio {ratio:.2f} or count {count} is outside range (ratio: {min_ratio}-{max_ratio}, count: {min_words}-{max_words}) for target {difficulty}. Retrying...")
                        continue
                
                # Derive achieved difficulty label
                achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                
                # USER MANDATE: Ensure no "ING" or "INGS" path sequences exist in Medium or Hard boards!
                if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                    if self._has_ing_sequence(board, depth):
                        print(f"[BoardGen] 🛠️ Sequence Sanitizer: Breaking 'ING' path on attempt {attempts}")
                        fb_upper = bonus_word.upper() if bonus_word else None
                        protected_positions = all_words_dict.get(fb_upper) if isinstance(all_words_dict.get(fb_upper), list) else embedded_path
                        self._guarantee_no_ing(board, depth, protected_positions=protected_positions)
                        if self._has_ing_sequence(board, depth):
                            self._guarantee_no_ing(board, depth, protected_positions=None)
                        all_words_dict = self._solve_board(board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=15.0, use_added_words=use_aw_flag)
                        count = len(all_words_dict)
                        ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
                        achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                        if self._has_ing_sequence(board, depth):
                            print(f"[BoardGen] ❌ ATTEMPT {attempts}: Board STILL has 'ING' sequence after sanitizer. Discarding...")
                            continue

                # Enforce global uniqueness: discard if board layout is already used
                board_hash = get_board_hash(board)
                if is_board_hash_used(board_hash):
                    print(f"[BoardGen] ATTEMPT {attempts}: Board layout already used globally ({board_hash}). TOSSING board and retrying...")
                    continue

                # --- OFFICIAL ACCEPTANCE: RESOLVE PATHS NOW ---
                all_words_dict = self._solve_board(
                    board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=30.0, use_added_words=use_aw_flag
                )
                all_words_dict = self._ensure_dictionary_distinct_words(
                    board, all_words_dict, dictionary, use_aw_flag, min_word_length, final_depth, depth, is_checkerboard, protected_positions=embedded_path, bonus_cell=None, difficulty=difficulty
                )
                final_count = len(all_words_dict)
                if not (min_words <= final_count <= max_words) or (is_aw_effective and final_count < 300):
                    print(f"[BoardGen] ATTEMPT {attempts}: Final solve count {final_count} does not match target range {min_words}-{max_words} (AW requires >= 300). Discarding board...")
                    continue

                print(f"[BoardGen] ✓ IRONCLAD COMPLIANT BOARD FOUND ({final_count} words @ {min_word_length}L+) on attempt {attempts}")
                
                # PICK EXACT-LENGTH BONUS WORD
                actual_bonus, all_words_dict = self._ensure_exact_bonus_word(
                    board, all_words_dict, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_aw_flag, bonus_cell=None, difficulty=difficulty
                )

                # CRITICAL RULE: Bonus Letter and Either/Or are NEVER together.
                # bonus_cell is ONLY generated when the format is explicitly "Bonus Letter".
                is_bonus_letter_fmt = _is_bonus_letter_format(safe_format)
                if is_bonus_letter_fmt:
                    if actual_bonus and actual_bonus in all_words_dict:
                        bonus_cell = all_words_dict[actual_bonus][0]
                    if not bonus_cell:
                        bonus_cell = (random.randint(0, rows-1), random.randint(0, cols-1))
                        if depth > 1: bonus_cell = (random.randint(0, depth-1), bonus_cell[0], bonus_cell[1])
                else:
                    bonus_cell = None
                
                if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                    self._guarantee_no_ing(board, depth, protected_positions=embedded_path)
                    if self._has_ing_sequence(board, depth):
                        self._guarantee_no_ing(board, depth, protected_positions=None)

                if bonus_cell:
                    all_words_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=10.0, bonus_cell=bonus_cell, use_added_words=use_aw_flag
                    )

                bonus_cell = _sanitize_special_tiles_for_format(board, board_format, bonus_cell)
                ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
                if difficulty == "Easy" and ratio > max_ratio:
                    board, all_words_dict, ratio = self._sanitize_uniqueness(board, depth, dictionary, min_word_length, max_ratio, rows, cols, min_words=min_words, max_words=max_words)
                
                target_diff_norm = _normalize_difficulty_base(difficulty)
                if target_diff_norm in ["Easy", "Medium", "Hard"]:
                    final_achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                    if final_achieved_diff != target_diff_norm:
                        if target_diff_norm == "Easy" and ratio > max_ratio:
                            board, all_words_dict, ratio = self._sanitize_uniqueness(board, depth, dictionary, min_word_length, max_ratio, rows, cols, min_words=min_words, max_words=max_words)
                            final_achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                        elif target_diff_norm in ["Medium", "Hard"] and ratio < min_ratio:
                            board, all_words_dict, ratio = self._boost_uniqueness(board, depth, dictionary, min_word_length, min_ratio, rows, cols, min_words=min_words)
                            final_achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                        if final_achieved_diff != target_diff_norm and attempts < 60:
                            print(f"[BoardGen] ATTEMPT {attempts}: Final ratio {ratio:.3f} classifies as '{final_achieved_diff}', expected '{target_diff_norm}'. Retrying...")
                            continue

                if mark_used and not mark_board_hash_used(board_hash):
                    print(f"[BoardGen] Race condition: board hash {board_hash} was already used. Retrying...")
                    continue
                return (
                    board,
                    sorted(list(all_words_dict.keys())),
                    bonus_cell,
                    board_format,
                    all_words_dict,
                    ratio,
                    actual_bonus.upper() if actual_bonus else None
                )
            else:
                print(f"[BoardGen] ✗ NON-COMPLIANT ({count} words). Retrying...")
                
                # Track best-effort layout
                dist = 0
                if count < min_words:
                    dist = min_words - count
                else:
                    dist = count - max_words
                    
                if dist < best_distance:
                    best_distance = dist
                    try:
                        if difficulty in ["Medium", "Hard"]:
                            self._guarantee_no_ing(board, depth, protected_positions=embedded_path)
                            if self._has_ing_sequence(board, depth):
                                self._guarantee_no_ing(board, depth, protected_positions=None)
                        # Solve with paths for best-effort
                        best_words_dict = self._solve_board(
                            board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_aw_flag
                        )
                        best_words_dict = self._ensure_dictionary_distinct_words(
                            board, best_words_dict, dictionary, use_aw_flag, min_word_length, final_depth, depth, is_checkerboard, protected_positions=embedded_path, bonus_cell=None, difficulty=difficulty
                        )
                        best_actual_bonus, best_words_dict = self._ensure_exact_bonus_word(
                            board, best_words_dict, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_aw_flag, bonus_cell=None, difficulty=difficulty
                        )
                        best_ratio = self.get_uniqueness_ratio(board, list(best_words_dict.keys()), rows, cols, dictionary, depth)
                        best_achieved_diff = self.get_difficulty_label(best_ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                        if best_achieved_diff in ["Medium", "Hard"] and self._has_ing_sequence(board, depth):
                            self._guarantee_no_ing(board, depth, protected_positions=None)
                            best_words_dict = self._solve_board(
                                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_aw_flag
                            )
                            best_ratio = self.get_uniqueness_ratio(board, list(best_words_dict.keys()), rows, cols, dictionary, depth)

                        best_bonus_cell = None
                        if _is_bonus_letter_format(safe_format):
                            if best_actual_bonus and best_actual_bonus in best_words_dict:
                                best_bonus_cell = best_words_dict[best_actual_bonus][0]
                            if not best_bonus_cell:
                                best_bonus_cell = (random.randint(0, rows-1), random.randint(0, cols-1))
                                if depth > 1: best_bonus_cell = (random.randint(0, depth-1), best_bonus_cell[0], best_bonus_cell[1])
                            best_words_dict = self._solve_board(
                                board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=10.0, bonus_cell=best_bonus_cell, use_added_words=use_aw_flag
                            )
                            
                        actual_format_for_best = board_format
                        if 'either/or' in str(board_format).lower():
                            _has_eo = any(
                                '/' in str(board[r][c]) if depth == 1 else
                                any('/' in str(board[f][r][c]) for f in range(depth))
                                for r in range(rows) for c in range(cols)
                            )
                            if not _has_eo:
                                actual_format_for_best = 'Normal'
                                print(f"[BoardGen] Either/Or placement failed — downgrading returned format to 'Normal'")
                        best_bonus_cell = _sanitize_special_tiles_for_format(board, actual_format_for_best, best_bonus_cell)
                        best_board_data = (
                            board,
                            sorted(list(best_words_dict.keys())),
                            best_bonus_cell,
                            actual_format_for_best,
                            best_words_dict,
                            best_ratio,
                            best_actual_bonus.upper() if best_actual_bonus else None
                        )
                    except Exception as e:
                        print(f"[BoardGen] Error preparing best-effort metadata: {e}")
                        
                # Early timeout or max attempts fallback to prevent clean slate fallback
                time_elapsed = time.time() - start_time
                if time_elapsed > timeout - 1.2 or attempts >= 80:
                    print(f"[BoardGen] Early exit: Nearing timeout or max attempts reached ({time_elapsed:.1f}s/attempts={attempts}). Returning best-effort (distance={best_distance}).")
                    if best_board_data and best_distance == 0:
                        b_words = best_board_data[1]
                        if not (use_aw_flag and len(b_words) < 300):
                            b_layout = best_board_data[0]
                            b_hash = get_board_hash(b_layout)
                            mark_board_hash_used(b_hash)
                            return best_board_data

        # FINAL FALLBACK (If timeout reached)
        if is_emergency:
            print("[BoardGen] !! EMERGENCY TIMEOUT REACHED. Returning None for instant pre-built fallback.")
            return None
        print("[BoardGen] !! TIMEOUT REACHED. FORCING EMERGENCY CLEAN SLATE.")
        return self._generate_emergency_compliant_board(dimensions, min_word_length, dictionary, board_format, word_count_range, difficulty, use_added_words=use_aw_flag, bonus_word=bonus_word)

    def _generate_emergency_compliant_board(self, dimensions, min_word_length, dictionary, board_format, word_count_range, difficulty, use_added_words=None, bonus_word=None):
        """
        USER MANDATE: NEVER return a non-compliant board. 
        We will loop until the target is met and strictly respect board formats, dictionary words, and bonus word length.
        """
        original_has_specific_mania = False
        if "mania" in str(board_format).lower():
            parts = str(board_format).strip().split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                original_has_specific_mania = True

        original_dict_name = str(dictionary).upper() if isinstance(dictionary, str) else ""
        base_dict_name = original_dict_name
        has_aw_suffix = False
        for _aw_suffix in ['+ AW', '+AW', '+ ADDED_WORDS', '+ADDED_WORDS']:
            if _aw_suffix in original_dict_name:
                base_dict_name = original_dict_name.replace(_aw_suffix, '').strip().strip('+').strip()
                has_aw_suffix = True
                break
        if not base_dict_name or base_dict_name in ['AW', 'ADDED_WORDS', 'ALL']:
            base_dict_name = 'NWL'
        dictionary = base_dict_name

        if use_added_words is None:
            use_aw_flag = has_aw_suffix
            if original_dict_name in ['AW', 'ADDED_WORDS', 'ALL']:
                use_aw_flag = True
            if use_added_words_ctx.get() is True:
                use_aw_flag = True
        else:
            use_aw_flag = bool(use_added_words or has_aw_suffix)

        use_added_words_ctx.set(use_aw_flag)
        difficulty = _normalize_difficulty_base(difficulty)

        if min_word_length is None:
            min_word_length = 3
        else:
            try:
                min_word_length = int(min_word_length)
            except:
                min_word_length = 3

        min_words, max_words = self._parse_word_count_range(word_count_range)
        if use_aw_flag or has_aw_suffix or original_dict_name in ["AW", "ADDED_WORDS", "ALL"] or "+ AW" in original_dict_name or "+AW" in original_dict_name:
            if min_words < 300 or str(word_count_range).strip() in ['50-100', '100-200', '200-300']:
                min_words, max_words = 300, 400
                word_count_range = '300-400'
        
        # Dimension Parsing
        if dimensions == "3x3x3": depth, rows, cols = 6, 3, 3
        else:
            parts = dimensions.split("x")
            depth, rows, cols = (map(int, parts) if len(parts) == 3 else (1, int(parts[0]), int(parts[1])))

        # Strict physical feasibility clamping for small boards in emergency generator
        num_tiles = depth * rows * cols
        if num_tiles <= 16:
            if use_aw_flag or has_aw_suffix:
                if min_word_length > 4:
                    min_word_length = 4  # 5L cannot physically reach 300 words on 4x4
                if min_words < 300 or word_count_range in ['50-100', '100-200', '200-300']:
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
            else:
                if min_word_length >= 4:
                    if min_words > 100 or word_count_range in ['200-300', '300-400', '400-500', '500+']:
                        min_words, max_words = (100, 199)
                        word_count_range = "100-200"
                else:  # min_word_length == 3
                    if min_words > 300 or word_count_range in ['400-500', '500+']:
                        min_words, max_words = (300, 399)
                        word_count_range = "300-400"
        elif num_tiles <= 24:
            if use_aw_flag or has_aw_suffix:
                if min_word_length > 5:
                    min_word_length = 5
                if min_words < 300 or word_count_range in ['50-100', '100-200', '200-300']:
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
            else:
                if min_word_length >= 5:
                    if min_words > 200 or word_count_range in ['300-400', '400-500', '500+']:
                        min_words, max_words = (200, 299)
                        word_count_range = "200-300"
                elif min_words > 400 or max_words > 499 or word_count_range == '500+':
                    min_words, max_words = (300, 399)
                    word_count_range = "300-400"
            
        safe_format = str(board_format or "").lower()
        if "equality freq" in safe_format:
            weights = LETTER_FREQ_EQUALITY
            best_board = None
            best_dist = float('inf')
            best_solve = None
            
            for _attempt in range(1, 51):
                if depth > 1:
                    board = [
                        [[random.choices(self.letters, weights=weights, k=1)[0] for _ in range(cols)] for _ in range(rows)]
                        for _ in range(depth)
                    ]
                else:
                    board = [
                        [random.choices(self.letters, weights=weights, k=1)[0] for _ in range(cols)]
                        for _ in range(rows)
                    ]
                final_solve = self._solve_board(
                    board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=10.0, use_added_words=use_aw_flag
                )
                count = len(final_solve)
                if count < min_words:
                    dist = min_words - count
                elif count > max_words:
                    dist = count - max_words
                else:
                    dist = 0
                if dist < best_dist:
                    best_dist = dist
                    best_board = board
                    best_solve = final_solve
                if dist == 0:
                    break
            
            board = best_board
            final_solve = best_solve
            final_depth = 12 if rows * cols >= 35 else 25
            final_solve = self._ensure_dictionary_distinct_words(
                board, final_solve, dictionary, use_aw_flag, min_word_length, final_depth, depth, False, protected_positions=None, bonus_cell=None, difficulty=difficulty
            )
            final_bonus, final_solve = self._ensure_exact_bonus_word(
                board, final_solve, bonus_word, dictionary, min_word_length, final_depth, depth, False, use_aw_flag, bonus_cell=None, difficulty=difficulty
            )
            ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)
            min_req_ratio, max_req_ratio = self._get_uniqueness_range(difficulty, rows, cols, dictionary, depth, min_word_length=min_word_length)
            if difficulty in ["Medium", "Hard"] and ratio < min_req_ratio:
                print(f"[BoardGen] (best_board fallback) Boosting uniqueness for {difficulty} board: current {ratio:.2%} < {min_req_ratio:.2%}")
                board, final_solve, ratio = self._boost_uniqueness(board, depth, dictionary, min_word_length, min_req_ratio, rows, cols, min_words=min_words)
            elif difficulty == "Easy" and ratio > max_req_ratio:
                print(f"[BoardGen] (best_board fallback) Sanitizing uniqueness for Easy board: current {ratio:.2%} > {max_req_ratio:.2%}")
                board, final_solve, ratio = self._sanitize_uniqueness(board, depth, dictionary, min_word_length, max_req_ratio, rows, cols, min_words=min_words, max_words=max_words)

            achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
            if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                self._guarantee_no_ing(board, depth, protected_positions=None)
                final_solve = self._solve_board(
                    board, dictionary, (0, 99999), min_word_length, max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_aw_flag
                )
                ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)

            bonus_cell = _sanitize_special_tiles_for_format(board, board_format, None)
            return (board, sorted(list(final_solve.keys())), bonus_cell, board_format, final_solve, ratio, final_bonus)
        
        _attempt = 0
        import random
        import time as _emergency_time
        _emergency_deadline = _emergency_time.time() + 4.0
        best_candidate = None
        best_candidate_dist = float('inf')
        while True:
            _attempt += 1
            print(f"[BoardGen] 🆘 EMERGENCY LOOP ATTEMPT {_attempt} (Target: {min_words}-{max_words})")
            
            # 1. Handle Mania letter selection and dynamic letter rotation if attempts are failing
            if "mania" in str(board_format).lower():
                parts = str(board_format).strip().split()
                if len(parts) < 2 or len(parts[0]) != 1 or not parts[0].isalpha() or (_attempt > 2 and _attempt % 2 == 0 and not original_has_specific_mania):
                    if random.random() < 0.33:
                        mania_letter = random.choice('AEIOU')
                    else:
                        mania_letter = random.choice('BCDFGHJKLMNPQRSTVWXYZ')
                    board_format = f"{mania_letter} Mania"
                    print(f"[BoardGen] [Emergency] Chosen/Rotated Mania letter to '{mania_letter}' on attempt {_attempt}")
                else:
                    mania_letter = parts[0].upper()
                self.active_mania_letter = mania_letter
            else:
                mania_letter = None
                self.active_mania_letter = None

            # 2. Setup Board based on format
            safe_format = str(board_format or "").lower()
            is_checkerboard = "checkerboard" in safe_format
            
            if min_word_length >= 4:
                weights = LETTER_FREQ_SUPER_DENSITY
            else:
                weights = LETTER_FREQ_EASY

            all_excluded = set()
            special_cells = []
            if is_checkerboard:
                if depth == 1:
                    board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, is_checkerboard=True, use_added_words=use_aw_flag)
                else:
                    board = self._create_checkerboard(rows, cols, weights, depth=depth, difficulty=difficulty)
            elif "either/or" in safe_format:
                board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, use_added_words=use_aw_flag)
                eo_cell = (random.randint(0, rows-1), random.randint(0, cols-1))
                special_cells.append(eo_cell)
                all_excluded.add(eo_cell)
                print(f"[BoardGen] Selected and protected Either/Or coordinate in emergency loop: {eo_cell}")
            else:
                board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=word_count_range, use_added_words=use_aw_flag)

            if bonus_word and isinstance(bonus_word, str) and len(bonus_word) >= 3:
                emb_p = self._embed_bonus_word_cube(board, bonus_word, is_checkerboard=is_checkerboard) if depth > 1 else self._embed_bonus_word(board, bonus_word, is_checkerboard=is_checkerboard)
                if emb_p:
                    all_excluded.update(emb_p)
                
            # 3. Apply Mania abundance and register cells as excluded to protect them
            if mania_letter:
                self._apply_mania_to_board(board, mania_letter, all_excluded, is_checkerboard=is_checkerboard, difficulty=difficulty, depth=depth)
                for f in range(depth):
                    for r in range(rows):
                        for c in range(cols):
                            cell = board[f][r][c] if depth > 1 else board[r][c]
                            if cell == mania_letter:
                                all_excluded.add((f, r, c) if depth > 1 else (r, c))

            # Optimization: One quick pass at max density (respecting protected cells)
            board = self._create_2000plus_board(
                rows, cols, dictionary, is_checkerboard, board, all_excluded, "Density",
                min_word_length, max_words, min_words, 0, 1, depth=depth, difficulty=difficulty, weights=weights,
                board_format=board_format, use_added_words=use_aw_flag
            )
            
            # Final Rescue Sweep to hit the target floor (protecting format tiles)
            board = self._perform_rescue_sweep(board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, all_excluded, difficulty, is_checkerboard=is_checkerboard, board_format=board_format, use_added_words=use_aw_flag)
            
            display_min = min_word_length
            final_solve = self._solve_board(board, dictionary, (0, 99999), display_min, max_depth=25, store_paths=True, timeout=30.0, use_added_words=use_aw_flag)
            count = len(final_solve)
            
            if count > max_words:
                board = self._perform_decimation_sweep(board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, all_excluded, difficulty, is_checkerboard=is_checkerboard, board_format=board_format, use_added_words=use_aw_flag)
                final_solve = self._solve_board(board, dictionary, (0, 99999), display_min, max_depth=25, store_paths=True, timeout=30.0, use_added_words=use_aw_flag)
                count = len(final_solve)
            
            # --- FINAL SANITIZATION (protecting format tiles) ---
            self._sanitize_rare_letters(board, depth, protected_positions=all_excluded, is_checkerboard=is_checkerboard, difficulty=difficulty, board_format=board_format, mania_letter=mania_letter)
            self._sanitize_letter_abundances(board, depth, board_format=board_format, protected_positions=all_excluded, is_checkerboard=is_checkerboard)
            
            # Solve to get intermediate ratio for sanitization decision
            inter_solve = self._solve_board(board, dictionary, (0, 99999), display_min, max_depth=12 if rows * cols >= 35 else 25, store_paths=False, timeout=10.0, use_added_words=use_aw_flag)
            inter_ratio = self.get_uniqueness_ratio(board, list(inter_solve.keys()), rows, cols, dictionary, depth)
            inter_diff = self.get_difficulty_label(inter_ratio, rows, cols, dictionary, depth, min_word_length=display_min)
            if difficulty in ["Medium", "Hard"] or inter_diff in ["Medium", "Hard"]:
                self._sanitize_forbidden_sequences(board, depth, protected_positions=all_excluded, is_checkerboard=is_checkerboard)
            
            # --- APPLY SPECIAL TILES (Either/Or slash format) AFTER ALL BOARD MANIPULATIONS ---
            if "either/or" in safe_format:
                ambiguity_resolved = False
                protected = set()
                if all_excluded:
                    for cell in all_excluded:
                        if isinstance(cell, (list, tuple)):
                            protected.add(tuple(cell))
                
                if depth > 1:
                    candidate_cells = [(f, r, c) for f in range(depth) for r in range(rows) for c in range(cols) if (f, r, c) not in protected]
                else:
                    candidate_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in protected]
                random.shuffle(candidate_cells)
                
                center_r, center_c = rows / 2.0 - 0.5, cols / 2.0 - 0.5
                if depth > 1:
                    candidate_cells.sort(key=lambda cell: abs(cell[1] - center_r) + abs(cell[2] - center_c))
                else:
                    candidate_cells.sort(key=lambda cell: abs(cell[0] - center_r) + abs(cell[1] - center_c))

                import time as _time
                _eo_deadline = _time.time() + 3.0

                best_eo_candidate = None
                best_eo_balance = -1.0

                for cell in candidate_cells[:30]:
                    if _time.time() > _eo_deadline:
                        print(f"[BoardGen] Either/Or deadline reached — using last valid board")
                        break
                    if depth > 1:
                        f, r, c = cell
                        orig = board[f][r][c]
                    else:
                        r, c = cell
                        f = 0
                        orig = board[r][c]
                        
                    if '/' in str(orig): continue
                    
                    orig_is_vowel = self._is_vowel(orig)
                    if orig_is_vowel:
                        partner_pool = [l for l in self.letters if not self._is_vowel(l)]
                    else:
                        partner_pool = [l for l in self.letters if self._is_vowel(l)]
                    partner_weights = [weights[self.letters.index(l)] for l in partner_pool]
                    k = min(8, len(partner_pool))
                    weighted_partners = random.choices(partner_pool, weights=partner_weights, k=k)
                    seen = set(); sampled_others = [x for x in weighted_partners if not (x in seen or seen.add(x))]
                    
                    found_valid = False
                    for other in sampled_others:
                        if _time.time() > _eo_deadline:
                            break
                        if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, other, r, c, f, depth=depth):
                            continue
                        
                        val = f"{sorted([orig, other])[0]}/{sorted([orig, other])[1]}"
                        if depth > 1:
                            board[f][r][c] = val
                        else:
                            board[r][c] = val
                        
                        if not self._has_either_or_ambiguity(board, dictionary, use_added_words=use_aw_flag):
                            l1, l2 = val.split('/')
                            l1, l2 = l1.upper(), l2.upper()
                            temp_words = self._solve_board(
                                board, dictionary, (0, 99999), display_min, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=1.0, use_added_words=use_aw_flag
                            )
                            if temp_words:
                                words_using_l1 = 0
                                words_using_l2 = 0
                                is_3d = len(board) == 6 and isinstance(board[0], list) and isinstance(board[0][0], list)
                                for w, path in temp_words.items():
                                    if cell in path:
                                        used_letter = None
                                        char_idx = 0
                                        for node in path:
                                            if is_3d:
                                                nf_n, nr_n, nc_n = node
                                                cell_val = str(board[nf_n][nr_n][nc_n]).upper()
                                            else:
                                                nr_n, nc_n = node
                                                cell_val = str(board[nr_n][nc_n]).upper()
                                            
                                            letters = cell_val.split('/') if '/' in cell_val else [cell_val]
                                            consumed = 0
                                            matched = None
                                            for letter in letters:
                                                expanded = 'QU' if letter == 'Q' else letter
                                                if w.upper().startswith(expanded, char_idx):
                                                    consumed = len(expanded)
                                                    matched = letter
                                                    break
                                            
                                            if node == cell:
                                                used_letter = matched
                                                break
                                            
                                            if consumed > 0:
                                                char_idx += consumed
                                            else:
                                                char_idx += 1
                                        
                                        if used_letter == l1:
                                            words_using_l1 += 1
                                        elif used_letter == l2:
                                            words_using_l2 += 1
                                
                                total_words_count = len(temp_words)
                                ratio_l1 = words_using_l1 / total_words_count if total_words_count > 0 else 0
                                ratio_l2 = words_using_l2 / total_words_count if total_words_count > 0 else 0
                                eo_ratio = (words_using_l1 + words_using_l2) / total_words_count if total_words_count > 0 else 0
                            else:
                                ratio_l1 = 0
                                ratio_l2 = 0
                                eo_ratio = 0
                                words_using_l1 = 0
                                words_using_l2 = 0
                            
                            balance_score = min(ratio_l1, ratio_l2)
                            print(f"[BoardGen] Tried Either/Or {val} at cell {cell}: {words_using_l1} words ({ratio_l1:.2%}) use {l1}, {words_using_l2} words ({ratio_l2:.2%}) use {l2}. Total: {eo_ratio:.2%}. Balance score: {balance_score:.2%}")
                            
                            if balance_score >= 0.10:
                                print(f"[BoardGen] * Perfect Either/Or candidate found at {cell} with balance score {balance_score:.2%}. Accepting immediately.")
                                best_eo_candidate = (cell, val, balance_score)
                                ambiguity_resolved = True
                                found_valid = True
                                break
                            
                            if balance_score > best_eo_balance:
                                best_eo_balance = balance_score
                                best_eo_candidate = (cell, val, balance_score)
                                
                        if depth > 1:
                            board[f][r][c] = orig
                        else:
                            board[r][c] = orig
                            
                    if found_valid:
                        break
                
                if not ambiguity_resolved and best_eo_candidate:
                    cell, val, balance_score = best_eo_candidate
                    if depth > 1:
                        board[cell[0]][cell[1]][cell[2]] = val
                    else:
                        board[cell[0]][cell[1]] = val
                    print(f"[BoardGen] * Selected best Either/Or candidate at {cell} with dual-letters {val} (balance score: {balance_score:.2%})")
                    ambiguity_resolved = True

                if not ambiguity_resolved:
                    print(f"[BoardGen] ATTEMPT {_attempt}: Either/Or board has ambiguity across all tested combinations. Retrying...")
                    continue

            # Re-solve after sweeps and sanitization for final confirmation (ALWAYS passing use_added_words=use_aw_flag!)
            final_depth = 12 if rows * cols >= 35 else 25
            final_solve = self._solve_board(
                board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=30.0, use_added_words=use_aw_flag
            )
            count = len(final_solve)

            # USER MANDATE: Ensure no "ING" or "INGS" path sequences exist in Medium or Hard boards inside emergency path too!
            ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)
            achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=display_min)
            if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                if self._has_ing_sequence(board, depth):
                    self._guarantee_no_ing(board, depth, protected_positions=all_excluded)
                    if self._has_ing_sequence(board, depth):
                        self._guarantee_no_ing(board, depth, protected_positions=None)
                    final_solve = self._solve_board(
                        board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=15.0, use_added_words=use_aw_flag
                    )
                    count = len(final_solve)
            
            matching_min_cnt = sum(1 for w in final_solve if len(w) == display_min)
            is_timed_out = (_emergency_time.time() >= _emergency_deadline) or (_attempt >= 5)

            # Track closest candidate
            if min_words <= count <= max_words:
                dist = 0
            elif count < min_words:
                dist = min_words - count
            else:
                dist = count - max_words
            if dist < best_candidate_dist:
                best_candidate_dist = dist
                best_candidate = (board, final_solve, count)

            if matching_min_cnt < 3 and not is_timed_out:
                print(f"[BoardGen] [Emergency] ATTEMPT {_attempt}: Board has only {matching_min_cnt} words of length {display_min} (needed >= 3). Retrying...")
                continue

            if min_words <= count <= max_words or is_timed_out:
                if min_words <= count <= max_words:
                    ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)
                    min_ratio, max_ratio = self._get_uniqueness_range(difficulty, rows, cols, dictionary, depth, min_word_length=min_word_length)
                    max_ratio_tries = 1
                    if _attempt <= max_ratio_tries and not is_timed_out:
                        relaxation = 0.05 * _attempt
                        adj_min = max(0.0, min_ratio - relaxation)
                        adj_max = min(1.0, max_ratio + relaxation)
                        if not (adj_min <= ratio <= adj_max):
                            print(f"[BoardGen] [Emergency] ATTEMPT {_attempt}: Uniqueness ratio {ratio:.2f} is outside range {adj_min:.2f}-{adj_max:.2f} (base: {min_ratio:.2f}-{max_ratio:.2f}) for target {difficulty}. Retrying...")
                            continue
                if is_timed_out and not (min_words <= count <= max_words):
                    if best_candidate and best_candidate[2] > 0:
                        board, final_solve, count = best_candidate
                    print(f"[BoardGen] ⚠️ EMERGENCY LOOP TIMEOUT: Reached attempt {_attempt} or deadline. Returning best effort with {count} words.")
                else:
                    print(f"[BoardGen] ✓ EMERGENCY COMPLIANCE SUCCESS: {count} words after {_attempt} emergency tries.")

                # Fallback metadata
                ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)
                min_req_ratio, max_req_ratio = self._get_uniqueness_range(difficulty, rows, cols, dictionary, depth, min_word_length=display_min)
                if difficulty in ["Medium", "Hard"] and ratio < min_req_ratio:
                    print(f"[BoardGen] Boosting uniqueness for {difficulty} board: current ratio {ratio:.2%}, min required {min_req_ratio:.2%}")
                    board, final_solve, ratio = self._boost_uniqueness(board, depth, dictionary, display_min, min_req_ratio, rows, cols, min_words=min_words)
                elif difficulty == "Easy" and ratio > max_req_ratio:
                    print(f"[BoardGen] Sanitizing uniqueness for Easy board: current ratio {ratio:.2%}, max allowed {max_req_ratio:.2%}")
                    board, final_solve, ratio = self._sanitize_uniqueness(board, depth, dictionary, display_min, max_req_ratio, rows, cols, min_words=min_words, max_words=max_words)
                
                final_solve = self._ensure_dictionary_distinct_words(
                    board, final_solve, dictionary, use_aw_flag, display_min, final_depth, depth, is_checkerboard, protected_positions=all_excluded, bonus_cell=None, difficulty=difficulty
                )
                final_bonus, final_solve = self._ensure_exact_bonus_word(
                    board, final_solve, bonus_word, dictionary, display_min, final_depth, depth, is_checkerboard, use_aw_flag, bonus_cell=None, difficulty=difficulty
                )

                bonus_cell = None
                if _is_bonus_letter_format(safe_format):
                    if final_bonus and final_bonus in final_solve:
                        bonus_cell = final_solve[final_bonus][0]
                    if not bonus_cell:
                        bonus_cell = (random.randint(0, rows-1), random.randint(0, cols-1))
                        if depth > 1: bonus_cell = (random.randint(0, depth-1), bonus_cell[0], bonus_cell[1])

                if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                    self._guarantee_no_ing(board, depth, protected_positions=all_excluded)
                    if self._has_ing_sequence(board, depth):
                        self._guarantee_no_ing(board, depth, protected_positions=None)

                if bonus_cell or (difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]):
                    final_solve = self._solve_board(
                        board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=10.0, bonus_cell=bonus_cell, use_added_words=use_aw_flag
                    )

                bonus_cell = _sanitize_special_tiles_for_format(board, board_format, bonus_cell)
                ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)
 
                if is_checkerboard and not self._is_checkerboard_layout(board, depth=depth):
                    self._verify_checkerboard_safeguard(board)
                    final_solve = self._solve_board(
                        board, dictionary, (0, 99999), display_min, max_depth=final_depth, store_paths=True, timeout=10.0, bonus_cell=bonus_cell, use_added_words=use_aw_flag
                    )
                    ratio = self.get_uniqueness_ratio(board, list(final_solve.keys()), rows, cols, dictionary, depth)

                board_hash = get_board_hash(board)
                if not mark_board_hash_used(board_hash):
                    print(f"[BoardGen] Race condition: emergency board hash {board_hash} was already used. Retrying...")
                    continue
                return (board, sorted(list(final_solve.keys())), bonus_cell, board_format, final_solve, ratio, final_bonus)
            else:
                print(f"[BoardGen] ✗ EMERGENCY ATTEMPT {_attempt} FAILED: {count} words is not in {min_words}-{max_words}")
    def _final_rare_letter_polish(self, board, depth, protected_positions=None, difficulty=None, board_format=None, mania_letter=None):
        """Final audit to clean rare letters and forbidden sequences."""
        is_chk = "checkerboard" in str(board_format).lower() if board_format else False
        self._sanitize_rare_letters(board, depth, protected_positions=protected_positions, is_checkerboard=is_chk, difficulty=difficulty, board_format=board_format, mania_letter=mania_letter)
        if _normalize_difficulty_base(difficulty) in ["Medium", "Hard"]:
            self._sanitize_forbidden_sequences(board, depth, protected_positions=protected_positions, is_checkerboard=is_chk)
        if is_chk and not self._is_checkerboard_layout(board, depth=depth):
            self._verify_checkerboard_safeguard(board)

    def _generate_io_base_board_procedure(
        self, dimensions, bonus_word, word_count_range, dictionary, min_word_length, difficulty, board_format="Normal", use_added_words=False, timeout=None
    ):
        """
        Special Procedure: IO and Base method of generating boards for high word counts.
        """
        import time
        import random
        
        start_time = time.time()
        best_board_data = None
        best_distance = float('inf')
        difficulty = _normalize_difficulty_base(difficulty)
        
        # 1. Parse dimensions and target counts
        if dimensions == "3x3x3":
            depth, rows, cols = 6, 3, 3
        else:
            parts = dimensions.split("x")
            depth, rows, cols = (map(int, parts) if len(parts) == 3 else (1, int(parts[0]), int(parts[1])))
        
        num_tiles = rows * cols * depth
        min_words, max_words = self._parse_word_count_range(word_count_range)
        if use_aw_flag or has_aw_suffix or original_dict_name in ["AW", "ADDED_WORDS", "ALL"] or "+ AW" in original_dict_name or "+AW" in original_dict_name:
            if min_words < 300 or str(word_count_range).strip() in ['50-100', '100-200', '200-300']:
                min_words, max_words = 300, 400
                word_count_range = '300-400'
        
        # Determine dictionary set to use for location-based word count checks
        from word_validator import word_validator
        dict_name = str(dictionary).upper()
        if difficulty == "Easy":
            opt_dict = dict_name
        else:
            opt_dict = "UniqueCSW" if dict_name == "CSW" else "UniqueNWL"
            
        print(f"[BoardGen] Running IO-Base Procedure for target {min_words}-{max_words} (Dict: {opt_dict}, Format: {board_format})")
        
        # Try up to 10 times to find a compliant board
        for attempt in range(10):
            if timeout is not None and (time.time() - start_time > timeout):
                print(f"[BoardGen] Procedure IO-Base: Timeout reached ({timeout}s). Stopping search.")
                break
                
            is_checkerboard = "checkerboard" in str(board_format).lower()
            weights = LETTER_FREQ_SUPER_DENSITY if min_words >= 200 else LETTER_FREQ_EASY
            base_board = self._create_normal_board(
                rows, cols, weights, depth=depth, difficulty=difficulty, 
                dictionary=dictionary, word_count_range=word_count_range, 
                is_checkerboard=is_checkerboard, use_added_words=use_added_words
            )
            
            # Embed bonus word if requested
            embedded_path = None
            if bonus_word:
                if depth > 1:
                    embedded_path = self._embed_bonus_word_cube(base_board, bonus_word, is_checkerboard=is_checkerboard)
                else:
                    embedded_path = self._embed_bonus_word(base_board, bonus_word, is_checkerboard=is_checkerboard)
                if not embedded_path:
                    continue
            
            all_positions = []
            for f in range(depth):
                for r in range(rows):
                    for c in range(cols):
                        pos = (f, r, c) if depth > 1 else (r, c)
                        if embedded_path and pos in embedded_path:
                            continue
                        if max_words >= 500:
                            all_positions.append(pos)
                        else:
                            val = (f + r + c) if depth > 1 else (r + c)
                            if val % 2 == 0:
                                all_positions.append(pos)
            
            random.shuffle(all_positions)
            
            final_board = [row[:] for row in base_board] if depth == 1 else [[[cell for cell in row] for row in plane] for plane in base_board]
            
            for pos in all_positions:
                if depth > 1:
                    best_letter = final_board[pos[0]][pos[1]][pos[2]]
                else:
                    best_letter = final_board[pos[0]][pos[1]]
                max_loc_words = -1
                
                test_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                if is_checkerboard:
                    f_val, r_val, c_val = (pos[0], pos[1], pos[2]) if depth > 1 else (0, pos[0], pos[1])
                    target_is_vowel = (f_val + r_val + c_val) % 2 != 0
                    test_pool = list("AEIOU") if target_is_vowel else list("BCDFGHJKLMNPQRSTVWXYZ")
                
                for char in test_pool:
                    if depth > 1:
                        final_board[pos[0]][pos[1]][pos[2]] = char
                    else:
                        final_board[pos[0]][pos[1]] = char
                        
                    depth_limit = 5 if difficulty == "Easy" else 7
                    words_at_loc = self._solve_board(
                        final_board, opt_dict, (0, 99999), min_word_length, 
                        max_depth=depth_limit, store_paths=False, timeout=1.0, must_include=pos, use_added_words=use_added_words
                    )
                    
                    count_at_loc = len(words_at_loc)
                    if count_at_loc > max_loc_words:
                        max_loc_words = count_at_loc
                        best_letter = char
                
                if depth > 1:
                    final_board[pos[0]][pos[1]][pos[2]] = best_letter
                else:
                    final_board[pos[0]][pos[1]] = best_letter
            
            # D. Sanitize rare letters and forbidden sequences
            if "equality freq" not in str(board_format).lower():
                self._sanitize_rare_letters(final_board, depth, protected_positions=embedded_path, is_checkerboard=is_checkerboard, difficulty=difficulty, board_format=board_format)
                self._sanitize_letter_abundances(final_board, depth, board_format=board_format, protected_positions=embedded_path, is_checkerboard=is_checkerboard)
                if difficulty in ["Medium", "Hard"]:
                    self._sanitize_forbidden_sequences(final_board, depth, protected_positions=embedded_path, is_checkerboard=is_checkerboard)
            
            # E. Solve final board to verify compliance
            final_depth = 25 if rows * cols <= 16 else 14
            final_solve = self._solve_board(
                final_board, dictionary, (0, 99999), min_word_length, 
                max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_added_words
            )
            final_count = len(final_solve)
            print(f"[BoardGen] Procedure IO-Base attempt {attempt} finished with count {final_count} (Target: {min_words}-{max_words})")
            
            ratio = self.get_uniqueness_ratio(final_board, list(final_solve.keys()), rows, cols, dictionary, depth)
            
            dist = 0
            if final_count < min_words:
                dist = min_words - final_count
            elif final_count > max_words:
                dist = final_count - max_words
                
            if dist == 0:
                board_hash = get_board_hash(final_board)
                if is_board_hash_used(board_hash):
                    print(f"[BoardGen] Procedure IO-Base: Board layout already used globally ({board_hash}). TOSSING board and retrying...")
                    continue

                ratio = self.get_uniqueness_ratio(final_board, list(final_solve.keys()), rows, cols, dictionary, depth)
                achieved_diff = self.get_difficulty_label(ratio, rows, cols, dictionary, depth, min_word_length=min_word_length)
                
                if difficulty in ["Medium", "Hard"] or achieved_diff in ["Medium", "Hard"]:
                    self._guarantee_no_ing(final_board, depth, protected_positions=embedded_path)
                    if self._has_ing_sequence(final_board, depth):
                        self._guarantee_no_ing(final_board, depth, protected_positions=None)
                    final_solve = self._solve_board(
                        final_board, dictionary, (0, 99999), min_word_length, 
                        max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_added_words
                    )
                    final_count = len(final_solve)
                    if not (min_words <= final_count <= max_words):
                        print(f"[BoardGen] Procedure IO-Base: Force broke 'ING' but final count {final_count} fell outside range. Retrying...")
                        continue
                    ratio = self.get_uniqueness_ratio(final_board, list(final_solve.keys()), rows, cols, dictionary, depth)

                actual_bonus, final_solve = self._ensure_exact_bonus_word(
                    final_board, final_solve, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_added_words, bonus_cell=None, difficulty=difficulty
                )
                bonus_cell = None
                if _is_bonus_letter_format(board_format) and actual_bonus and actual_bonus in final_solve:
                    bonus_cell = final_solve[actual_bonus][0]
                bonus_cell = _sanitize_special_tiles_for_format(final_board, board_format, bonus_cell)

                if _normalize_difficulty_base(difficulty) in ["Medium", "Hard"] and self._has_ing_sequence(final_board, depth):
                    self._guarantee_no_ing(final_board, depth, protected_positions=None)
                    final_solve = self._solve_board(
                        final_board, dictionary, (0, 99999), min_word_length, 
                        max_depth=final_depth, store_paths=True, timeout=10.0, use_added_words=use_added_words
                    )
                    ratio = self.get_uniqueness_ratio(final_board, list(final_solve.keys()), rows, cols, dictionary, depth)
                
                if not mark_board_hash_used(board_hash):
                    print(f"[BoardGen] Race condition: Procedure IO-Base board hash {board_hash} was already used. Retrying...")
                    continue
                return (
                    final_board,
                    sorted(list(final_solve.keys())),
                    bonus_cell,
                    board_format,
                    final_solve,
                    ratio,
                    actual_bonus,
                )
            else:
                if dist < best_distance:
                    best_distance = dist
                    actual_bonus, final_solve = self._ensure_exact_bonus_word(
                        final_board, final_solve, bonus_word, dictionary, min_word_length, final_depth, depth, is_checkerboard, use_added_words, bonus_cell=None, difficulty=difficulty
                    )
                    bonus_cell = None
                    if _is_bonus_letter_format(board_format) and actual_bonus and actual_bonus in final_solve:
                        bonus_cell = final_solve[actual_bonus][0]
                    bonus_cell = _sanitize_special_tiles_for_format(final_board, board_format, bonus_cell)
                            
                    best_board_data = (
                        final_board,
                        sorted(list(final_solve.keys())),
                        bonus_cell,
                        board_format,
                        final_solve,
                        ratio,
                        actual_bonus,
                    )
                
        if best_board_data:
            print(f"[BoardGen] Procedure IO-Base: returning relaxed best effort board (distance={best_distance})")
            board_hash = get_board_hash(best_board_data[0])
            mark_board_hash_used(board_hash)
            return best_board_data
            
        return None

    def _parse_word_count_range(self, word_count_range):
        """Parse word count range using Pattern-Aware Regex"""
        if isinstance(word_count_range, tuple):
            return word_count_range

        if not isinstance(word_count_range, str):
            return (100, 200)

        import re
        
        # 1. Look for explicit dash range (e.g. "50-100" or "Words: 50-100")
        # Pattern: digits, optional spaces, dash, optional spaces, digits
        range_match = re.search(r'(\d+)\s*-\s*(\d+)', word_count_range)
        if range_match:
            low = int(range_match.group(1))
            high = int(range_match.group(2))
            if high in [100, 200, 300, 400, 500]:
                high = high - 1
            return (low, high)
            
        # 2. Look for open-ended range (e.g. "200+" or "500+")
        plus_match = re.search(r'(\d+)\s*\+', word_count_range)
        if plus_match:
            return (int(plus_match.group(1)), 99999)
            
        # 3. Fallback: Just the first number found if no range pattern
        nums = re.findall(r'\d+', word_count_range)
        if nums:
            # If we see many numbers (like in a full summary), skip the first few (dims, time)
            # and look for the one that looks like a range.
            # But the patterns above should catch 99% of cases.
            val = int(nums[-1]) # Take the LAST number if all else fails
            return (val, val + 50)

        return (100, 200) # Safety floor

        if word_count_range in ["1500+", "2000+"]:
            return (500, 99999)  # Backward compatibility

        # Default to no restrictions
        return (0, float("inf"))

    def _validate_word_count(self, word_count, min_words, max_words):
        """Check if word count falls within the required range"""
        return min_words <= word_count <= max_words

    def _test_board_formats(
        self, dimensions, bonus_word, word_count_range, dictionary, min_words, max_words, min_word_length=3
    ):
        """Test both board formats and return the faster one that meets requirements"""
        import time

        rows, cols = map(int, dimensions.split("x"))
        results = {}

        # Test Checkerboard format
        print(f"[BoardGen] Testing Checkerboard format...")
        start = time.time()
        board_cb = self._create_checkerboard(rows, cols, LETTER_FREQ_EASY)
        # Use depth 10 for INITIAL TESTING pass to avoid timeout
        words_cb = self._solve_board(
            board_cb, dictionary, word_count_range, min_word_length, max_depth=10, store_paths=False
        )
        time_cb = time.time() - start
        valid_cb = self._validate_word_count(len(words_cb), min_words, max_words)
        results["Checkerboard"] = (time_cb, len(words_cb), valid_cb)
        print(f"[BoardGen] Checkerboard: {time_cb:.2f}s, {len(words_cb)} words, {'VALID' if valid_cb else 'INVALID'}")

        # Test Normal format
        print(f"[BoardGen] Testing Normal format...")
        start = time.time()
        board_normal = self._create_normal_board(rows, cols, LETTER_FREQ_EASY)
        # Use depth 10 for INITIAL TESTING pass
        words_normal = self._solve_board(
            board_normal, dictionary, word_count_range, min_word_length, max_depth=10, store_paths=False
        )
        time_normal = time.time() - start
        valid_normal = self._validate_word_count(len(words_normal), min_words, max_words)
        results["Normal"] = (time_normal, len(words_normal), valid_normal)
        print(
            f"[BoardGen] Normal: {time_normal:.2f}s, {len(words_normal)} words, {'VALID' if valid_normal else 'INVALID'}"
        )

        # Choose faster valid method, or just faster method if neither is valid
        if valid_cb and valid_normal:
            return "Checkerboard" if time_cb < time_normal else "Normal"
        elif valid_cb:
            return "Checkerboard"
        elif valid_normal:
            return "Normal"
        else:
            # Neither is valid, return faster one
            return "Checkerboard" if time_cb < time_normal else "Normal"

    def _get_weights(self, difficulty):
        """Standard letter weights for different difficulties"""
        if difficulty == "Easy":
            return LETTER_FREQ_EASY
        else:
            return LETTER_FREQ_USER

    def _sanitize_uniqueness(self, board, *args, **kwargs):
        """Actively sanitize the board to lower its uniqueness ratio below max_ratio by replacing letters that form unique words."""
        if len(args) >= 6:
            depth, dictionary, min_word_length, max_ratio, rows, cols = args[:6]
        elif len(args) == 1 and not isinstance(args[0], int):
            dictionary = args[0]
            max_ratio = kwargs.get('max_ratio', 0.15)
            depth = kwargs.get('depth', 1)
            min_word_length = kwargs.get('min_word_length', 3)
            rows = kwargs.get('rows', len(board) if board else 4)
            cols = kwargs.get('cols', len(board[0]) if board and isinstance(board[0], (list, str)) else 4)
        else:
            depth = kwargs.get('depth', args[0] if len(args) > 0 else 1)
            dictionary = kwargs.get('dictionary', args[1] if len(args) > 1 else 'NWL')
            min_word_length = kwargs.get('min_word_length', args[2] if len(args) > 2 else 3)
            max_ratio = kwargs.get('max_ratio', args[3] if len(args) > 3 else 0.15)
            rows = kwargs.get('rows', args[4] if len(args) > 4 else (len(board) if board else 4))
            cols = kwargs.get('cols', args[5] if len(args) > 5 else (len(board[0]) if board and isinstance(board[0], (list, str)) else 4))
        min_words = kwargs.get('min_words', None)
        max_words = kwargs.get('max_words', None)
        all_words_dict = self._solve_board(
            board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=5.0
        )
        ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
        if ratio <= max_ratio:
            return board, all_words_dict, ratio
            
        unique_set = self._get_difficulty_set(dictionary)
        if not unique_set:
            return board, all_words_dict, ratio
            
        val_ctx = use_added_words_ctx.get()
        if val_ctx is None:
            from word_validator import word_validator
            val_ctx = word_validator.use_added_words
        from word_validator import word_validator

        # We will do up to 8 iterations of cell replacement
        is_chk = self._is_checkerboard_layout(board, depth=depth)
        for iteration in range(8):
            # 1. Identify which words are unique
            unique_words = [w for w in all_words_dict if w in unique_set]
            if not unique_words:
                break
                
            # 2. Count how many unique words pass through each cell
            cell_counts = {}
            for w in unique_words:
                paths = all_words_dict[w]
                if paths and isinstance(paths[0], (list, tuple)) and isinstance(paths[0][0], (int, float)):
                    paths = [paths]
                for path in paths:
                    for cell in path:
                        cell_counts[cell] = cell_counts.get(cell, 0) + 1
                    
            if not cell_counts:
                break
                
            # Sort cells by unique word count descending
            sorted_cells = sorted(cell_counts.items(), key=lambda x: x[1], reverse=True)
            
            # Try cells one by one until we find one we can optimize
            optimized_any = False
            for target_cell, count in sorted_cells:
                orig_char = board[target_cell[0]][target_cell[1]][target_cell[2]] if depth > 1 else board[target_cell[0]][target_cell[1]]
                
                best_char = None
                best_ratio = ratio
                best_words_dict = all_words_dict
                
                is_chk = self._is_checkerboard_layout(board, depth=depth)
                orig_is_v = self._is_vowel(orig_char)
                if is_chk:
                    test_letters = ['E', 'A', 'I', 'O', 'U'] if orig_is_v else ['R', 'T', 'N', 'S', 'L', 'C', 'D', 'P', 'M', 'H', 'B', 'G']
                else:
                    test_letters = ['E', 'A', 'R', 'I', 'O', 'T', 'N', 'S', 'L', 'C', 'D', 'P', 'M', 'H', 'U', 'B', 'G']
                min_acceptable_words = max(min_words or 0, int(len(all_words_dict) * 0.70))
                for char in test_letters:
                    if char == orig_char:
                        continue
                    if depth > 1:
                        board[target_cell[0]][target_cell[1]][target_cell[2]] = char
                    else:
                        board[target_cell[0]][target_cell[1]] = char
                        
                    temp_dict = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=2.0
                    )
                    temp_ratio = self.get_uniqueness_ratio(board, list(temp_dict.keys()), rows, cols, dictionary, depth)
                    
                    if temp_ratio < best_ratio and len(temp_dict) >= min_acceptable_words and (max_words is None or len(temp_dict) <= max_words):
                        best_ratio = temp_ratio
                        best_char = char
                        best_words_dict = temp_dict
                
                if best_char:
                    if depth > 1:
                        board[target_cell[0]][target_cell[1]][target_cell[2]] = best_char
                    else:
                        board[target_cell[0]][target_cell[1]] = best_char
                    ratio = best_ratio
                    all_words_dict = best_words_dict
                    print(f"[BoardGen] Sanitized uniqueness at cell {target_cell}: replaced {orig_char} with {best_char}. New ratio: {ratio:.2%}")
                    optimized_any = True
                    break
                else:
                    # Revert
                    if depth > 1:
                        board[target_cell[0]][target_cell[1]][target_cell[2]] = orig_char
                    else:
                        board[target_cell[0]][target_cell[1]] = orig_char
            
            if not optimized_any or ratio <= max_ratio:
                break
                    
        if is_chk and not self._is_checkerboard_layout(board, depth=depth):
            self._verify_checkerboard_safeguard(board)
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=5.0
            )
            ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)

        return board, all_words_dict, ratio

    def _boost_uniqueness(self, board, *args, **kwargs):
        """Actively boost the board's uniqueness ratio above min_ratio by replacing common letters with rare ones."""
        if len(args) >= 6:
            depth, dictionary, min_word_length, min_ratio, rows, cols = args[:6]
        elif len(args) == 1 and not isinstance(args[0], int):
            dictionary = args[0]
            min_ratio = kwargs.get('min_ratio', 0.28)
            depth = kwargs.get('depth', 1)
            min_word_length = kwargs.get('min_word_length', 3)
            rows = kwargs.get('rows', len(board) if board else 4)
            cols = kwargs.get('cols', len(board[0]) if board and isinstance(board[0], (list, str)) else 4)
        else:
            depth = kwargs.get('depth', args[0] if len(args) > 0 else 1)
            dictionary = kwargs.get('dictionary', args[1] if len(args) > 1 else 'NWL')
            min_word_length = kwargs.get('min_word_length', args[2] if len(args) > 2 else 3)
            min_ratio = kwargs.get('min_ratio', args[3] if len(args) > 3 else 0.28)
            rows = kwargs.get('rows', args[4] if len(args) > 4 else (len(board) if board else 4))
            cols = kwargs.get('cols', args[5] if len(args) > 5 else (len(board[0]) if board and isinstance(board[0], (list, str)) else 4))
        min_words = kwargs.get('min_words', 0)
        all_words_dict = self._solve_board(
            board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=5.0
        )
        ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)
        if ratio >= min_ratio:
            return board, all_words_dict, ratio

        min_acceptable_words = max(min_words, int(len(all_words_dict) * 0.80)) if min_words else int(len(all_words_dict) * 0.70)
        rare_boosters = ['J', 'Z', 'X', 'Q', 'K', 'V', 'W', 'Y', 'B', 'F']
        vowel_boosters = ['U', 'O', 'I']
        is_chk = self._is_checkerboard_layout(board, depth=depth)
        for iteration in range(5):
            if ratio >= min_ratio:
                break
            best_cell = None
            best_char = None
            best_ratio = ratio
            best_dict = all_words_dict

            for r in range(rows):
                for c in range(cols):
                    for f in range(depth):
                        orig = board[f][r][c] if depth > 1 else board[r][c]
                        if orig == getattr(self, 'active_mania_letter', None):
                            continue
                        if orig in ['E', 'T', 'A', 'O', 'I', 'N', 'S', 'R']:
                            orig_is_v = self._is_vowel(orig)
                            if is_chk:
                                cand_boosters = vowel_boosters if orig_is_v else rare_boosters
                            else:
                                cand_boosters = rare_boosters
                            for b_char in cand_boosters:
                                if depth > 1: board[f][r][c] = b_char
                                else: board[r][c] = b_char

                                temp_dict = self._solve_board(
                                    board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=2.0
                                )
                                temp_ratio = self.get_uniqueness_ratio(board, list(temp_dict.keys()), rows, cols, dictionary, depth)
                                if temp_ratio > best_ratio and len(temp_dict) >= min_acceptable_words:
                                    best_ratio = temp_ratio
                                    best_cell = (f, r, c) if depth > 1 else (r, c)
                                    best_char = b_char
                                    best_dict = temp_dict
                                if depth > 1: board[f][r][c] = orig
                                else: board[r][c] = orig
                                if temp_ratio >= min_ratio and len(temp_dict) >= min_acceptable_words:
                                    break
                            if best_ratio >= min_ratio:
                                break
                    if best_ratio >= min_ratio:
                        break

            if best_cell and best_char:
                if depth > 1: board[best_cell[0]][best_cell[1]][best_cell[2]] = best_char
                else: board[best_cell[0]][best_cell[1]] = best_char
                ratio = best_ratio
                all_words_dict = best_dict
                print(f"[BoardGen] Boosted uniqueness at cell {best_cell}: new ratio {ratio:.2%}, words {len(all_words_dict)}")
            else:
                break

        if is_chk and not self._is_checkerboard_layout(board, depth=depth):
            self._verify_checkerboard_safeguard(board)
            all_words_dict = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=True, timeout=5.0
            )
            ratio = self.get_uniqueness_ratio(board, list(all_words_dict.keys()), rows, cols, dictionary, depth)

        return board, all_words_dict, ratio

    def _create_normal_board(self, rows, cols, weights, depth=1, difficulty="Easy", dictionary=None, word_count_range=None, is_checkerboard=False, use_added_words=False):
        """Create board using Overwriting Word Soup method for 2D, or random letters for 3D"""
        if depth > 1:
            return [
                [[random.choices(self.letters, weights=weights, k=1)[0] for _ in range(cols)] for _ in range(rows)]
                for _ in range(depth)
            ]

        board = [[' ' for _ in range(cols)] for _ in range(rows)]
        
        # Get words from dictionary of length 5-10 (Excluding ING words as requested!)
        valid_words = []
        if dictionary:
            if isinstance(dictionary, str):
                dict_name = dictionary.upper()
                clean_dict_name = dict_name.replace("+ AW", "").replace("+AW", "").replace("ADDED", "").strip()
                if clean_dict_name not in ["NWL", "CSW"]:
                    clean_dict_name = "NWL"
                import os
                
                if difficulty in ["Medium", "Hard"]:
                    from tally_divisions import is_tally_divisions_enabled, is_word_hard_by_tally
                    if is_tally_divisions_enabled():
                        base_dir = os.path.dirname(os.path.abspath(__file__))
                        dict_file = 'added_words' if clean_dict_name == 'AW' else clean_dict_name
                        path = os.path.join(base_dir, 'dictionaries', f"{dict_file}.txt")
                        try:
                            with open(path, "r") as f:
                                full_words = [line.strip().upper() for line in f if line.strip()]
                            hard_words = [w for w in full_words if is_word_hard_by_tally(w)]
                            if hard_words:
                                dictionary = hard_words
                                print(f"[BoardGen] Using TALLY DIVISIONS HARD dictionary ({len(dictionary)} words) for {difficulty} Word Soup.")
                            else:
                                loaded_dict = self._get_difficulty_set(clean_dict_name)
                                dictionary = list(loaded_dict) if loaded_dict else ["EXAMPLE", "BOARDS", "PUZZLE", "BOGGLE", "WONDER"]
                        except Exception as e:
                            print(f"[BoardGen] Error loading tally hard words: {e}")
                            loaded_dict = self._get_difficulty_set(clean_dict_name)
                            dictionary = list(loaded_dict) if loaded_dict else ["EXAMPLE", "BOARDS", "PUZZLE", "BOGGLE", "WONDER"]
                    else:
                        # Load unique set for Medium/Hard (e.g. uniqueNWL.txt)
                        loaded_dict = self._get_difficulty_set(clean_dict_name)
                        if loaded_dict:
                            dictionary = list(loaded_dict)
                            print(f"[BoardGen] Using UNIQUE dictionary (unique{clean_dict_name}.txt) for {difficulty} Word Soup.")
                        else:
                            print(f"[BoardGen] ⚠️ Failed to load unique set for {clean_dict_name}. Using fallback words.")
                            dictionary = ["EXAMPLE", "BOARDS", "PUZZLE", "BOGGLE", "WONDER"]
                else:
                    # Load common/non-unique dictionary for Easy (e.g. NWL.txt minus uniqueNWL)
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    dict_file = 'added_words' if clean_dict_name == 'AW' else clean_dict_name
                    path = os.path.join(base_dir, 'dictionaries', f"{dict_file}.txt")
                    try:
                        with open(path, "r") as f:
                            raw_words = [line.strip().upper() for line in f if line.strip()]
                        loaded_unique = self._get_difficulty_set(clean_dict_name)
                        if loaded_unique:
                            common_words = [w for w in raw_words if w not in loaded_unique]
                            dictionary = common_words if common_words else raw_words
                        else:
                            dictionary = raw_words
                        print(f"[BoardGen] Using {len(dictionary)} COMMON words for Easy Word Soup.")
                    except Exception as e:
                        print(f"[BoardGen] Error loading full dictionary {clean_dict_name}: {e}. Using fallback words.")
                        dictionary = ["EXAMPLE", "BOARDS", "PUZZLE", "BOGGLE", "WONDER"]
                
                # Append custom added words if enabled (only for Medium / Hard so Easy isn't corrupted with hard words)
                if use_added_words and difficulty != "Easy":
                    from word_validator import word_validator
                    if word_validator.added_words:
                        dictionary = list(dictionary) + list(word_validator.added_words)
                        print(f"[BoardGen] Appended {len(word_validator.added_words)} custom added words to the Word Soup pool.")
                        
        # Determine number of words and length range based on grid size & target range
        num_cells = rows * cols
        min_words, max_words = self._parse_word_count_range(word_count_range) if word_count_range else (100, 200)
        
        # Determine base word lengths
        if difficulty in ["Medium", "Hard"]:
            if num_cells <= 16:  # 4x4
                min_len, max_len = 5, 7
            elif num_cells <= 24:  # 4x6
                if max_words <= 100:
                    min_len, max_len = 6, 8
                else:
                    min_len, max_len = 5, 7
            elif num_cells <= 35:  # 5x7
                min_len, max_len = 6, 9
            else:  # 6x8 / Cube
                min_len, max_len = 6, 10
        else:
            if num_cells <= 16:  # 4x4
                min_len, max_len = 5, 7
            elif num_cells <= 24:  # 4x6
                if max_words <= 100:
                    min_len, max_len = 6, 8
                else:
                    min_len, max_len = 5, 7
            elif num_cells <= 35:  # 5x7
                min_len, max_len = 7, 10
            else:  # 6x8 / Cube
                min_len, max_len = 7, 10

        # Scale num_words_to_embed dynamically
        if max_words <= 100:  # e.g., 50-100
            if num_cells <= 16: num_words_to_embed = 8
            elif num_cells <= 24: num_words_to_embed = 12
            elif num_cells <= 35: num_words_to_embed = 16
            else: num_words_to_embed = 20
        elif max_words <= 200:  # e.g., 100-200
            if num_cells <= 16: num_words_to_embed = 15
            elif num_cells <= 24: num_words_to_embed = 22
            elif num_cells <= 35: num_words_to_embed = 28
            else: num_words_to_embed = 32
        elif max_words <= 300:  # e.g., 200-300
            if num_cells <= 16: num_words_to_embed = 25
            elif num_cells <= 24: num_words_to_embed = 32
            elif num_cells <= 35: num_words_to_embed = 38
            else: num_words_to_embed = 42
        else:  # e.g., 300-400 or 500+
            if difficulty in ["Medium", "Hard"]:
                if num_cells <= 16: num_words_to_embed = 30
                elif num_cells <= 24: num_words_to_embed = 45
                elif num_cells <= 35: num_words_to_embed = 45
                else: num_words_to_embed = 60
            else:
                if num_cells <= 16: num_words_to_embed = random.randint(15, 20)
                elif num_cells <= 24: num_words_to_embed = random.randint(20, 25)
                elif num_cells <= 35: num_words_to_embed = 30
                else: num_words_to_embed = 45

        if dictionary:
            valid_words = [w for w in dictionary if min_len <= len(w) <= max_len and not w.upper().endswith("ING") and not w.upper().endswith("INGS")]
            if difficulty == "Easy":
                uniques_nwl = self._get_difficulty_set("NWL")
                uniques_csw = self._get_difficulty_set("CSW")
                valid_words = [w for w in valid_words if w not in uniques_nwl and w not in uniques_csw]
            
        if not valid_words:
            # Fallback if no dictionary passed or no words of that length
            valid_words = ["EXAMPLE", "BOARDS", "PUZZLE", "BOGGLE", "WONDER"]
            
        # Force-embed some custom added words if "+ AW" is enabled
        forced_aw = []
        if use_added_words:
            from word_validator import word_validator
            if word_validator.added_words:
                suitable_aw = [w.upper() for w in word_validator.added_words if min_len <= len(w) <= max_len and not w.upper().endswith("ING") and not w.upper().endswith("INGS")]
                if suitable_aw:
                    num_to_force = min(10, len(suitable_aw))
                    forced_aw = random.sample(suitable_aw, num_to_force)
                    print(f"[BoardGen] Force-embedding {len(forced_aw)} custom added words into grid: {forced_aw[:5]}...")
        
        # Remove forced words from the pool to avoid duplicates, then sample the rest
        remaining_pool = [w for w in valid_words if w not in forced_aw]
        num_remaining = max(0, num_words_to_embed - len(forced_aw))
        sampled_others = random.sample(remaining_pool, min(num_remaining, len(remaining_pool))) if remaining_pool else []
        random.shuffle(sampled_others)
        
        # Prepend forced_aw so they are embedded first on the empty board
        selected_words = forced_aw + sampled_others
        
        def get_neighbors(r, c):
            neighbors = []
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0: continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        neighbors.append((nr, nc))
            return neighbors

        # Keep track of cells occupied by forced words to protect them from being overwritten
        protected_cells = set()

        def find_random_path(length, protect=True, allow_fallback=True, prefer_center=False):
            # Try 50 times to find a path that doesn't overwrite protected cells
            for _ in range(50):
                if prefer_center and rows >= 3 and cols >= 3:
                    min_r, max_r = max(0, (rows - 1) // 4), min(rows - 1, (3 * rows) // 4)
                    min_c, max_c = max(0, (cols - 1) // 4), min(cols - 1, (3 * cols) // 4)
                    start_r = random.randint(min_r, max_r)
                    start_c = random.randint(min_c, max_c)
                else:
                    start_r = random.randint(0, rows - 1)
                    start_c = random.randint(0, cols - 1)
                if protect and (start_r, start_c) in protected_cells:
                    continue
                path = [(start_r, start_c)]
                possible = True
                for _ in range(length - 1):
                    curr_r, curr_c = path[-1]
                    neighbors = get_neighbors(curr_r, curr_c)
                    valid_neighbors = [n for n in neighbors if n not in path]
                    if protect:
                        valid_neighbors = [n for n in valid_neighbors if n not in protected_cells]
                    if not valid_neighbors:
                        possible = False
                        break
                    if prefer_center and len(valid_neighbors) > 1:
                        center_r, center_c = (rows - 1) / 2.0, (cols - 1) / 2.0
                        weights = [1.0 / (1.0 + (nr - center_r) ** 2 + (nc - center_c) ** 2) for nr, nc in valid_neighbors]
                        path.append(random.choices(valid_neighbors, weights=weights, k=1)[0])
                    else:
                        path.append(random.choice(valid_neighbors))
                if possible:
                    return path
            
            # Fallback: only allowed for forced words
            if protect and allow_fallback:
                return find_random_path(length, protect=False, allow_fallback=False, prefer_center=prefer_center)
            return None

        # Define checkerboard path finder if needed
        def find_checkerboard_path(word, protect=True, allow_fallback=True, prefer_center=False):
            # Try 40 times to find a path
            for _ in range(40):
                if prefer_center and rows >= 3 and cols >= 3:
                    min_r, max_r = max(0, (rows - 1) // 4), min(rows - 1, (3 * rows) // 4)
                    min_c, max_c = max(0, (cols - 1) // 4), min(cols - 1, (3 * cols) // 4)
                    start_r = random.randint(min_r, max_r)
                    start_c = random.randint(min_c, max_c)
                else:
                    start_r = random.randint(0, rows - 1)
                    start_c = random.randint(0, cols - 1)
                if protect and (start_r, start_c) in protected_cells:
                    continue
                first_is_vowel = (start_r + start_c) % 2 != 0
                if self._is_vowel(word[0]) != first_is_vowel:
                    continue
                    
                path = [(start_r, start_c)]
                possible = True
                for i in range(1, len(word)):
                    curr_r, curr_c = path[-1]
                    neighbors = get_neighbors(curr_r, curr_c)
                    valid_neighbors = []
                    for nr, nc in neighbors:
                        if (nr, nc) in path:
                            continue
                        if protect and (nr, nc) in protected_cells:
                            continue
                        neighbor_is_vowel = (nr + nc) % 2 != 0
                        if self._is_vowel(word[i]) == neighbor_is_vowel:
                            valid_neighbors.append((nr, nc))
                            
                    if not valid_neighbors:
                        possible = False
                        break
                    if prefer_center and len(valid_neighbors) > 1:
                        center_r, center_c = (rows - 1) / 2.0, (cols - 1) / 2.0
                        weights = [1.0 / (1.0 + (nr - center_r) ** 2 + (nc - center_c) ** 2) for nr, nc in valid_neighbors]
                        path.append(random.choices(valid_neighbors, weights=weights, k=1)[0])
                    else:
                        path.append(random.choice(valid_neighbors))
                    
                if possible:
                    return path
            
            if protect and allow_fallback:
                return find_checkerboard_path(word, protect=False, allow_fallback=False, prefer_center=prefer_center)
            return None

        print(f"[BoardGen] Word Soup: Embedding {len(selected_words)} words on {rows}x{cols} grid (Checkerboard={is_checkerboard})...")
        for word in selected_words:
            path = None
            is_forced = (word in forced_aw)
            prefer_center_word = is_forced or (len(selected_words) > 0 and word == selected_words[0])
            for _ in range(10): # Try 10 times to find a path
                if is_checkerboard:
                    path = find_checkerboard_path(word, protect=True, allow_fallback=is_forced, prefer_center=prefer_center_word)
                else:
                    path = find_random_path(len(word), protect=True, allow_fallback=is_forced, prefer_center=prefer_center_word)
                if path:
                    break
            if path:
                for i, (r, c) in enumerate(path):
                    board[r][c] = word[i]
                if is_forced:
                    protected_cells.update(path)
                    
        # Fill remaining empty cells with random letters
        # If target word count is low, use consonant-biased sparse weights to fill empty cells
        # to prevent generating massive accidental words.
        fill_weights = weights
        if max_words <= 100:
            # Reduce vowels and common letters aggressively for low targets
            fill_weights = list(weights)
            for idx, char in enumerate(self.letters):
                if char in "AEIOU":
                    fill_weights[idx] = max(1, int(fill_weights[idx] * 0.20))
                elif char in "TRSN":
                    fill_weights[idx] = max(1, int(fill_weights[idx] * 0.35))
        elif max_words <= 200 and num_cells >= 24:
            # For large boards, 100-200 is also a low target compared to connection count
            fill_weights = list(weights)
            for idx, char in enumerate(self.letters):
                if char in "AEIOU":
                    fill_weights[idx] = max(1, int(fill_weights[idx] * 0.30))
                elif char in "TRSN":
                    fill_weights[idx] = max(1, int(fill_weights[idx] * 0.50))
        
        if is_checkerboard:
            vowel_indices = [self.letters.index(char) for char in VOWELS]
            consonant_indices = [self.letters.index(char) for char in CONSONANTS]
            vowel_weights = [fill_weights[i] for i in vowel_indices]
            consonant_weights = [fill_weights[i] for i in consonant_indices]

            for r in range(rows):
                for c in range(cols):
                    if board[r][c] == ' ':
                        if (r + c) % 2 == 0:
                            board[r][c] = random.choices(CONSONANTS, weights=consonant_weights, k=1)[0]
                        else:
                            board[r][c] = random.choices(VOWELS, weights=vowel_weights, k=1)[0]
        else:
            for r in range(rows):
                for c in range(cols):
                    if board[r][c] == ' ':
                        board[r][c] = random.choices(self.letters, weights=fill_weights, k=1)[0]
                    
        # Check and break up any "ING" sequences (no "ING" or "INGS" paths allowed on Medium/Hard)
        if difficulty in ["Medium", "Hard"]:
            def dfs_ing(r, c, idx, visited, path):
                if idx == 3:
                    return True
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0: continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                            if board[nr][nc] == "ING"[idx]:
                                visited.add((nr, nc))
                                path.append((nr, nc))
                                if dfs_ing(nr, nc, idx + 1, visited, path):
                                    return True
                                path.pop()
                                visited.remove((nr, nc))
                return False

            attempts = 0
            while attempts < 15:
                found_path = None
                for r in range(rows):
                    for c in range(cols):
                        if board[r][c] == 'I':
                            visited = {(r, c)}
                            path = [(r, c)]
                            if dfs_ing(r, c, 1, visited, path):
                                found_path = path
                                break
                    if found_path:
                        break
                
                if not found_path:
                    break
                
                # Found an "ING" path, let's break it up by replacing the 'G' tile with a non-I/N/G letter
                gr, gc = found_path[2]
                replacement_letters = [l for l in "ABCDEFHJKLMOPQRSTUVWXY" if l not in ['I', 'N', 'G']]
                board[gr][gc] = random.choice(replacement_letters)
                print(f"[BoardGen] Broke up ING sequence at {found_path} by replacing G with {board[gr][gc]}")
                attempts += 1

        return board
        
        # USER REQUEST: Vowel Density Floor
        # If the random board has < 25% vowels, it's likely a "dead board" for high-min words.
        v_floor = int(rows * cols * 0.25)
        v_count = self._count_vowels(board)
        if v_count < v_floor:
            vowels = [l for l in self.letters if self._is_vowel(l)]
            v_weights = [weights[self.letters.index(l)] for l in vowels]
            consonant_tiles = [(r, c) for r in range(rows) for c in range(cols) if not self._is_vowel(board[r][c])]
            random.shuffle(consonant_tiles)
            for _ in range(v_floor - v_count):
                if not consonant_tiles: break
                tr, tc = consonant_tiles.pop()
                board[tr][tc] = random.choices(vowels, weights=v_weights, k=1)[0]
        
        # Q/U Logic: Ensure Q has a chance for U but avoid redundant clusters
        for r in range(rows):
            for c in range(cols):
                if board[r][c] == "Q":
                    has_u = False
                    neighbors = []
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < rows and 0 <= nc < cols and (dr != 0 or dc != 0):
                                neighbors.append((nr, nc))
                                if board[nr][nc] == "U": has_u = True
                    if not has_u and neighbors:
                        nr, nc = random.choice(neighbors)
                        board[nr][nc] = "U"
        return board

    def _create_checkerboard(self, rows, cols, weights, depth=1, difficulty="Easy"):
        """Create checkerboard pattern (consonants/vowels) with weighted letters.
        To ensure it alternates 'diagonally', we use row % 2."""
        vowel_indices = [self.letters.index(c) for c in VOWELS]
        consonant_indices = [self.letters.index(c) for c in CONSONANTS]

        vowel_weights = [weights[i] for i in vowel_indices]
        consonant_weights = [weights[i] for i in consonant_indices]

        if depth > 1:
            # Initialize 3D structure with Nones to prevent IndexError in sequence checks
            board = [[[None for _ in range(cols)] for _ in range(rows)] for _ in range(depth)]
            for f in range(depth):
                for r in range(rows):
                    for c in range(cols):
                        # Try a few times to avoid ING
                        for _ in range(3):
                            # Checkerboard pattern in 3D: (f+r+c)%2 == 0 is Consonant, == 1 is Vowel
                            if (f + r + c) % 2 == 0:
                                char = random.choices(CONSONANTS, weights=consonant_weights, k=1)[0]
                            else:
                                char = random.choices(VOWELS, weights=vowel_weights, k=1)[0]

                            if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, char, r, c, f, depth=depth):
                                continue

                            board[f][r][c] = char
                            break
                        if board[f][r][c] is None:
                            # FALLBACK: Maintain parity
                            if (f + r + c) % 2 == 0:
                                board[f][r][c] = random.choices(CONSONANTS, weights=consonant_weights, k=1)[0]
                            else:
                                board[f][r][c] = random.choices(VOWELS, weights=vowel_weights, k=1)[0]
            return board

        board = [[None for _ in range(cols)] for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                # Try a few times to avoid ING
                for _ in range(3):
                    if (r + c) % 2 == 0:
                        char = random.choices(CONSONANTS, weights=consonant_weights, k=1)[0]
                    else:
                        char = random.choices(VOWELS, weights=vowel_weights, k=1)[0]

                    if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, char, r, c, 0, depth=1):
                        continue

                    board[r][c] = char
                    break

                if board[r][c] is None:
                    # FALLBACK: Maintain parity
                    # (r+c)%2 == 0 is Consonant, == 1 is Vowel
                    if (r + c) % 2 == 0:
                        board[r][c] = random.choices(CONSONANTS, weights=consonant_weights, k=1)[0]
                    else:
                        board[r][c] = random.choices(VOWELS, weights=vowel_weights, k=1)[0]
        return board

    def _create_2000plus_board(
        self,
        rows,
        cols,
        dictionary,
        is_checkerboard=False,
        board=None,
        excluded_cells=None,
        target_type="Density",
        min_word_length=3,
        max_words=999,
        min_words=0,
        min_r=0.0,
        max_r=1.0,
        depth=1,
        difficulty="Medium",
        bonus_word="",
        weights=None,
        board_format="Normal",
        use_added_words=False
    ):
        """
        Iterative Optimization (IO)
        target_type: 'Density' (max words) or 'Uniqueness' (70% unique words)
        """
        bonus_word_upper = bonus_word.upper() if bonus_word else ""
        max_ing = bonus_word_upper.count("ING")
        if excluded_cells is None:
            excluded_cells = set()

        def get_weighted_score(words_dict_keys):
            # length-weighted scoring with heavy bonuses for 7L+ words (preservation)
            s = 0
            for w in words_dict_keys:
                wl = len(w)
                if wl >= 8:
                    s += 1000
                elif wl >= 7:
                    s += 500
                elif wl >= 6:
                    s += 100
                else:
                    s += wl - 2
            return s

        # Use weights provided from generate_board or difficulty instead of hardcoded Easy (Density)
        if weights is None:
            weights = self._get_weights(difficulty) if difficulty else LETTER_FREQ_USER
        if board is None:
            if is_checkerboard:
                board = self._create_checkerboard(rows, cols, weights, depth=depth, difficulty=difficulty)
            else:
                board = self._create_normal_board(rows, cols, weights, depth=depth, difficulty=difficulty, dictionary=dictionary, word_count_range=f"{min_words}-{max_words}", use_added_words=use_added_words)

        # Determine number of passes
        pass_count = 1
        if target_type == "Density":
            if rows * cols >= 35:
                # User Request: High minimum lengths (7L+) are very hard even on large grids.
                # Standard density only needs 1 pass, but 7L+ needs more effort.
                pass_count = 3 if min_word_length >= 7 else 1
            elif min_words >= 200:
                pass_count = 4 # High Density targets need more passes to pack words (4x4)
            elif min_word_length >= 7:
                pass_count = 3
        else:  # Uniqueness target
            if rows * cols >= 35:
                pass_count = 2 if min_word_length >= 7 else 1
            elif min_word_length >= 5:
                pass_count = 2

        # [DBG] 3D-O1: For 3D Cubes, 1 pass is ALWAYS enough due to massive connectivity.
        if depth > 1:
            pass_count = 1
        print(f"[BoardGen] IO Optimization ({target_type}): {pass_count} pass(es) for min_length={min_word_length}")

        unique_set = self._get_difficulty_set(dictionary)

        start_io_time = time.time()

        # PERFORMANCE: 4x4 grids are fast to solve, so we can afford more passes for high-density
        is_4x4 = rows * cols == 16
        # USER REQUEST: Ensure 100+ and 200+ boards on 4x4 are consistently found.
        # We need at least 2 passes for 100+ and 4 passes for 200+.
        if is_4x4:
            if min_words >= 200: max_passes = 4
            elif min_words >= 100: max_passes = 2
            else: max_passes = 1
        else:
            max_passes = pass_count

        # Use a more targeted dictionary for Uniqueness optimization to match Java's speed/efficiency
        # PERFORMANCE: For 4x4 grids, the full dictionary is fast enough. 
        # Using 'Unique' dictionaries (5L+) on 4x4 can miss 3L/4L words during density calc.
        original_dictionary = dictionary
        if target_type == "Uniqueness" and not is_4x4:
            if dictionary.upper() == "NWL":
                dictionary = "UniqueNWL"
            elif dictionary.upper() == "CSW":
                dictionary = "UniqueCSW"

        start_overall_io_time = time.time()
        for p in range(1, max_passes + 1):
            if depth > 1:
                tiles = [
                    (f, r, c)
                    for f in range(depth)
                    for r in range(rows)
                    for c in range(cols)
                    if (f, r, c) not in excluded_cells
                ]
                random.shuffle(tiles)
            else:
                if rows * cols >= 35:
                    # Java-style Checkerboard IO & Base pass for 5x7 / 6x8: optimize only (r+c)%2 == 0 in row order
                    tiles = [(r, c) for r in range(rows) for c in range(cols) if (r + c) % 2 == 0 and (r, c) not in excluded_cells]
                else:
                    tiles = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in excluded_cells]
                    random.shuffle(tiles)

            # --- PERFORMANCE: Initial metrics for incremental update ---
            cells_counter = 0
            start_io_time = time.time()
            v_total = rows * cols * depth
            v_count_global = self._count_vowels(board)

            # Define default solve depth before tile loop to prevent UnboundLocalError if tiles list is empty
            num_cells = rows * cols * depth
            if num_cells >= 35:
                current_solve_depth = max(min_word_length + 2, 10)
            elif num_cells >= 24:
                current_solve_depth = 11 if depth > 1 else 10
            else:
                if is_4x4 and min_words >= 200:
                    current_solve_depth = 20
                else:
                    current_solve_depth = 11 if min_word_length >= 5 else 8 if (is_4x4 and min_words >= 150) else 9

            for tile in tiles:
                # CRITICAL: Total timeout for all passes combined to prevent background thread stalls
                # For large grids, 15s of optimization is plenty; if not met, fallback is better.
                # USER REQUEST: For high-density 4x4 (200+), we need more time for 4 passes.
                tls_deadline = getattr(_BOARD_GEN_TLS, 'deadline', None)
                if tls_deadline and time.time() > tls_deadline:
                    print(f"[BoardGen] IO Caller Deadline reached. Returning current state.")
                    return board
                io_timeout = 15 if rows * cols >= 35 else 40 if (is_4x4 and min_words >= 100) else 18
                elapsed_io = time.time() - start_overall_io_time
                if elapsed_io > io_timeout:
                    print(f"[BoardGen] IO Global Timeout reached ({elapsed_io:.1f}s > {io_timeout}s). Returning current state.")
                    return board

                if depth > 1:
                    f, r, c = tile
                else:
                    r, c = tile
                    f = 0
                cells_counter += 1
                # PERFORMANCE: Adaptive depth-capping and tile-skipping for speed
                # On large grids (>= 35 cells), IO is extremely powerful. We can skip many tiles 
                # and still hit targets, dramatically reducing load times.
                if num_cells >= 35:
                    # FOR LARGE GRIDS: Depth 10 is sufficient to 'see' target words (6-8L)
                    current_solve_depth = max(min_word_length + 2, 10)
                    # 2D Large (5x7, 6x8): 75% skip is enough even for high density
                    # 3D Cubes (54 cells): 90% skip due to massive connectivity
                    # USER REQUEST: For high-min rounds (7L+), skip FEWER tiles to ensure we hit targets.
                    if min_word_length >= 7:
                        skip_prob = 0.5 if depth > 1 else 0.10 # Reduced skip for 7L+
                    else:
                        skip_prob = 0.9 if depth > 1 else 0.75
                    if random.random() < skip_prob:
                        continue
                elif num_cells >= 24:
                    current_solve_depth = 11 if depth > 1 else 10
                    if random.random() < 0.2:
                        continue
                else:
                    # 4x4 boards (16 cells)
                    # USER REQUEST: For high-min rounds (5L+), increase depth to capture more long words.
                    # Ultra-dense 200+ targets need depth 20+ to correctly count all permutations.
                    if is_4x4 and min_words >= 200:
                        current_solve_depth = 20
                    else:
                        current_solve_depth = 11 if min_word_length >= 5 else 8 if (is_4x4 and min_words >= 150) else 9

                # Check for Early Exist before we start modifying this tile again to see if we're done
                # PERFORMANCE: 200+ targets need precision. Solving every 2nd tile caughts success earlier.
                eval_freq = 2 if (is_4x4 and min_words >= 150) else 4 if is_4x4 else 6
                if cells_counter % eval_freq == 0:
                    # Restore original dictionary for the eval check
                    try:
                        current_words_eval = self._solve_board(
                            board,
                            original_dictionary,
                            (0, 99999),
                            min_word_length,
                            max_depth=current_solve_depth,
                            store_paths=False,
                            timeout=1.5,
                            use_added_words=use_added_words
                        )
                    except TimeoutError:
                        current_words_eval = {}
                    count_eval = len(current_words_eval)

                    # Calidate uniqueness (User Request: Use all words for small grid uniqueness)
                    if rows * cols < 35:
                        relevant_ev = list(current_words_eval.keys())
                    else:
                        relevant_ev = [w for w in current_words_eval if 6 <= len(w) <= 8]

                    from word_validator import word_validator
                    count_rel_ev = len(relevant_ev)
                    count_u_ev = sum(1 for w in relevant_ev if (w in unique_set) or (use_added_words and w in word_validator.added_words))
                    ratio_u_ev = count_u_ev / count_rel_ev if count_rel_ev > 0 else 0

                    if min_words <= count_eval <= max_words and min_r <= ratio_u_ev <= max_r:
                        print(f"[BoardGen] SUCCESS: Target met mid-round at cell {cells_counter}. Returning board.")
                        return board
                    elif count_eval > max_words + 150:
                        # SAFETY: Prevent bloat in high-connectivity grids (3D)
                        print(f"[BoardGen] Word count overshoot ({count_eval} > {max_words}). Returning latest safe state.")
                        return board

                # --- UNIFIED STEPWISE READ (User Request: Align IO with NWL Authority) ---
                # PERFORMANCE: For 4x4 grids, we reduce the individual solver timeout to 0.05s 
                # (down from 0.3s) to allow for hundreds of swaps within a reasonable 10s budget.
                inner_timeout = 0.05 if is_4x4 else 0.12 if num_cells < 35 else 0.15
                try:
                    initial_results = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=current_solve_depth, store_paths=False, timeout=inner_timeout, use_added_words=use_added_words
                    )
                except TimeoutError:
                    # If it somehow still raises (though it shouldn't after my next change), return empty
                    initial_results = {}

                def calculate_composite_value(words_dict_keys):
                    # Robust weighted scoring: Value = (Length-Weight + Long-Word-Bonus) * Multiplier
                    v = 0
                    for w in words_dict_keys:
                        l = len(w)
                        bonus = 0
                        if l >= 8:
                            bonus = 1000  # Massive preservation bonus for long words
                        elif l >= 7:
                            bonus = 500
                        elif l >= 6:
                            bonus = 100

                        base_val = (l - 2) + bonus

                        # Multiplier Logic (User Request: Protect common long words)
                        # All 6L+ words are 'High Value' (15x) if we are doing Density optimization.
                        # IF we are doing Uniqueness optimization, ONLY provide the 15x multiplier if actually in unique set.
                        val_ctx = use_added_words_ctx.get()
                        if val_ctx is None:
                            from word_validator import word_validator
                            val_ctx = word_validator.use_added_words

                        from word_validator import word_validator
                        is_unique = (w in unique_set) or (val_ctx and w in word_validator.added_words)

                        if target_type == "Uniqueness":
                            multiplier = 15 if is_unique else 1
                        else:
                            # Density optimization: prioritize long words regardless of uniqueness
                            multiplier = 15 if (is_unique or l >= 6) else 1

                        v += base_val * multiplier
                    return v

                curr_count = calculate_composite_value(initial_results.keys())
                curr_auth_count = len(initial_results)
                best_count_w = curr_auth_count  # Track the word count of the best configuration so far

                # STOP if we are already at or near max_words during Density optimization
                if target_type == "Density" and curr_auth_count >= max_words:
                    print(
                        f"[BoardGen] Target density reached during pass {p} ({curr_auth_count} >= {max_words}). Stopping further tiles."
                    )
                    return board

                # When using Unique dict, all words are unique by definition
                curr_unique = curr_count
                curr_ratio = 1.0  # (Since dictionary = UniqueSet)

                old_char = board[f][r][c] if depth > 1 else board[r][c]
                best_char = old_char

                # Test pool of letters
                # PATTERN-AWARE: If it's a Checkerboard, we MUST only test Vowels on vowel cells and Consonants on consonant cells
                if is_checkerboard:
                    # Checkerboard pattern: (f + r + c) % 2 == 1 is Vowel in 3D, (r + c) % 2 == 1 in 2D
                    target_is_vowel = (f + r + c) % 2 != 0 if depth > 1 else (r + c) % 2 != 0
                    if target_is_vowel:
                        test_pool = list(VOWELS)
                    else:
                        # Limit consonant pool for massive speedup on large grids
                        test_pool = list("STRNLDC") + [random.choice("MPHBFGWY") for _ in range(3)]
                else:
                    if target_type == "Density":
                        if min_words >= 200:
                            # User Request: If aiming for high density, use most common English letters
                            # Expand pool for 4x4 to ensure we don't hit variety-plateaus
                            test_pool = list("ETAOINSRDL") + (list("BCUMH") if is_4x4 else [])
                            # Priority for 4x4 high-density: Vowels
                            if is_4x4: test_pool = list("AEIOU") + test_pool
                        elif max_words <= 150 and rows * cols >= 35 and min_word_length <= 4:
                            # User Request: On large grids with low word targets, we need RARE letters to prevent
                            # word counts from exploding. Using standard English frequency makes 100 counts impossible.
                            # ONLY APPLY THIS IF MIN LENGTH IS SMALL (3L or 4L). 
                            # High-min rounds (7L+) are naturally sparse and need common letters.
                            if difficulty == "Easy":
                                # For Easy sparse boards, use a more balanced pool to keep uniqueness low
                                test_pool = list("ETAOINSRDL") + list("BCUMFVGPH")
                            else:
                                # USER REQUEST: Limit rare letters. We only add them to the pool if not already on board.
                                rare_pool = []
                                for rl in "ZXQJK":
                                    # Use ironclad rare limit check (Max 1 each, Max 3 total)
                                    if not self._is_rare_limited(board, rl, depth):
                                        rare_pool.append(rl)
                                test_pool = rare_pool + list("VWYPFBHC") + [random.choice("ETAOINSR") for _ in range(2)]
                        else:
                            # Limit density search to relevant letters for HUGE speedup
                            test_pool = list("ETAOINSRHDLU") + [
                                random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(3)
                            ]
                    else:
                        # Hard round optimization
                        # Even when optimizing for uniqueness, we need some common letters to form words
                        if curr_count < max_words // 3:
                            test_pool = list("ETAOINSRHDLU")
                        else:
                            test_pool = list(RARE_SET) + list("ETAO")

                random.shuffle(test_pool)

                # PERFORMANCE: Scale test pool by grid size
                # JAVA ALIGNMENT: Reduced sampling to prevent long synchronous hangs
                if is_4x4:
                    sample_size = 12 if min_words >= 200 else (8 if min_words >= 100 else 5)
                elif num_cells >= 48:
                    # 6x8 grids: cap at 4 samples to ensure completion under 20s
                    # USER REQUEST: For high-min rounds (7L+), increase sample size to ensure connectivity
                    sample_size = 4 if (min_words >= 200 or min_word_length >= 7) else 2 
                else:
                    sample_size = 2 # 4x6, 3x3x3 speedup (from 4)
                test_pool = test_pool[:sample_size]

                for char in test_pool:
                    # Enforce letter abundance limits except in specialized Mania formats
                    if self._is_abundance_limited(board, char, board_format=board_format, depth=depth):
                        continue

                    # User Request: Highly localized checks for forbidden sequences (like ING) during optimization
                    # to prevent them from leaking into the final board.
                    if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(
                        board, char, r, c, f if depth > 1 else 0, depth=depth
                    ):
                        continue

                    if depth > 1:
                        board[f][r][c] = char
                    else:
                        board[r][c] = char

                    # Optimization: Incremental vowel ratio enforcement
                    if not is_checkerboard:
                        old_v = self._is_vowel(old_char)
                        new_v = self._is_vowel(char)
                        v_count = v_count_global - (1 if old_v else 0) + (1 if new_v else 0)
                        
                        # For High Density targets, allow a significantly broader vowel range to facilitate long word connectivity
                        if target_type == "Density":
                             # If we are failing to hit the target, allow even more vowels (up to 50% for 7L+ boards)
                             max_v_ratio = 0.55 if (min_word_length >= 5 or min_words >= 200) else 0.44
                             min_v_ratio = 0.25
                        else:
                             # Uniqueness optimization (Hard rounds)
                             max_v_ratio = 0.45
                             min_v_ratio = 0.25

                        if not (min_v_ratio <= v_count / v_total <= max_v_ratio):
                            continue  # Skip letters that break vowel ratio during optimization

                    # --- OPTIMIZED FORBIDDEN SEQUENCE ENFORCEMENT ---
                    # User Request: ING sequences not permissible in Medium and Hard
                    if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(
                        board, char, r, c, f if depth > 1 else 0, depth=depth
                    ):
                        continue

                    # Test results against Authority dictionary
                    results = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, max_depth=current_solve_depth, store_paths=False, timeout=inner_timeout, use_added_words=use_added_words
                    )
                    val = calculate_composite_value(results.keys())
                    count_w = len(results)

                    is_overshooting = count_w > max_words
                    is_undershooting = count_w < min_words

                    if target_type == "Uniqueness":
                        # Mode (Hard): Maximize unique value, but strictly handle word count limits (especially on 6x8)
                        if not is_overshooting and (val > curr_count or (val == curr_count and count_w > best_count_w)):
                            # Standard improvement (Under limit)
                            curr_count = val
                            best_count_w = count_w
                            best_char = char
                        elif is_overshooting:
                            # Reduction phase: Force word count down towards max_words
                            # We accept ANY change that reduces word count significantly, OR
                            # a change that reduces word count slightly while keeping/improving value.
                            if count_w < best_count_w:
                                # Improvement in terms of limit compliance.
                                # We accept it if val gain is positive OR if val drop is small (<10%)
                                if val >= curr_count * 0.90:
                                    curr_count = val
                                    best_count_w = count_w
                                    best_char = char
                            elif val > curr_count * 1.2 and count_w <= best_count_w:
                                # Significant value gain with no count penalty.
                                curr_count = val
                                best_count_w = count_w
                                best_char = char
                    else:  # Density target
                        # Mode (Easy/Medium): Maximize density (Points/Word)
                        # USER REQUEST: If undershooting, prioritize raw count over point-value to hit floor.
                        if is_undershooting:
                            if count_w > best_count_w or (count_w == best_count_w and val > curr_count):
                                curr_count = val
                                best_count_w = count_w
                                best_char = char
                        elif not is_overshooting and (val > curr_count or (val == curr_count and count_w > best_count_w)):
                            # Standard improvement (Under limit)
                            curr_count = val
                            best_count_w = count_w
                            best_char = char
                        elif is_overshooting:
                            # Reduction phase (Highly strict for 6x8)
                            # Priority 1: Count reduction
                            if count_w < best_count_w:
                                # Accept if it stays within 15% of previous value density
                                if (val / count_w) >= (curr_count / best_count_w) * 0.85:
                                    curr_count = val
                                    best_count_w = count_w
                                    best_char = char

                # Apply best found character for this tile
                if best_char != old_char:
                    v_count_global = v_count_global - (1 if self._is_vowel(old_char) else 0) + (1 if self._is_vowel(best_char) else 0)

                if depth > 1:
                    board[f][r][c] = best_char
                else:
                    board[r][c] = best_char

                # Cleanup before move to next cell (No dictionary swap needed here)

            # Pass complete check
            # Restore original dictionary for the final eval check of the pass
            dictionary = original_dictionary

            # JAVA ALIGNMENT: Always evaluate against the AUTHORITATIVE dictionary (NWL/CSW) at the end of a pass
            # to ensure the mid-round word list is accurate.
            test_solve_all = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=current_solve_depth, store_paths=False
            )
            total_words = len(test_solve_all)

            # Uniqueness check for early exit (Use accurate length-aware filter)
            if rows * cols < 35:
                relevant_final = list(test_solve_all.keys())
            else:
                relevant_final = [w for w in test_solve_all if len(w) >= min_word_length]

            val_ctx = use_added_words_ctx.get()
            if val_ctx is None:
                from word_validator import word_validator
                val_ctx = word_validator.use_added_words

            from word_validator import word_validator
            count_rel_final = len(relevant_final)
            count_unique = sum(1 for w in relevant_final if (w.upper() in unique_set) or (val_ctx and w.upper() in word_validator.added_words))
            curr_r = count_unique / count_rel_final if count_rel_final > 0 else 0
            print(f"[BoardGen] Pass {p} complete. Count: {total_words}, Unique: {curr_r:.1%}")

            # EARLY EXIT if we satisfied EVERYTHING
            if min_words <= total_words <= max_words and min_r <= curr_r <= max_r:
                print(f"[BoardGen] SUCCESS: Early exit after pass {p} - All targets met.")
                break

            if target_type == "Density" and total_words >= max_words:
                print(
                    f"[BoardGen] Target density reached after pass {p} ({total_words} >= {max_words}). Stopping pass early."
                )
                break

        return board

    def _perform_decimation_sweep(self, board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, excluded, difficulty, rescue_depth=12, protected_path=None, is_checkerboard=False, board_format="Normal", use_added_words=False):
        """
        Reduce word count by replacing high-density cells with 'dead' letters.
        """
        import time
        start_time = time.time()
        
        # Flatten protected cells
        protected_cells = set()
        if protected_path:
            for cell in protected_path:
                if isinstance(cell, (list, tuple)):
                    protected_cells.add(tuple(cell))

        effective_depth = min(rescue_depth, max(10, min_word_length + 4), 12)
        # Solve board initially with store_paths=True to build a heat map of cell popularity
        current_solve = self._solve_board(board, dictionary, (0, 99999), min_word_length, max_depth=effective_depth, store_paths=True, use_added_words=use_added_words)
        current_count = len(current_solve)
        if current_count <= max_words: return board
        
        print(f"[BoardGen] 🔨 OPTIMIZED DECIMATION SWEEP START (Current: {current_count}, Max: {max_words})")
        
        # Build cell contribution map
        coord_freqs = {}
        for w, path in current_solve.items():
            for node in path:
                coord_freqs[node] = coord_freqs.get(node, 0) + 1

        # Collect positions and sort them by contribution to word count (highest first)
        positions = []
        for f in range(depth):
            for r in range(rows):
                for c in range(cols):
                    pos = (f, r, c) if depth > 1 else (r, c)
                    if pos not in excluded and pos not in protected_cells:
                        positions.append(pos)
        
        # Sort positions by frequency in the solve paths (most popular first)
        positions.sort(key=lambda p: coord_freqs.get(p, 0), reverse=True)
        
        dead_chars = ["Z", "X", "Q", "J", "K", "V", "W", "G", "F", "B", "P", "M", "H"]
        
        for pos in positions:
            if time.time() - start_time > 2.5: break # Hard time limit
            time.sleep(0.002)  # Yield GIL
            f_p, r_p, c_p = (pos[0], pos[1], pos[2]) if depth > 1 else (0, pos[0], pos[1])
            
            if is_checkerboard:
                target_is_vowel = (f_p + r_p + c_p) % 2 != 0 if depth > 1 else (r_p + c_p) % 2 != 0
                if target_is_vowel:
                    continue # Skip vowel cells since we don't have dead vowels!
            
            old_char = board[f_p][r_p][c_p] if depth > 1 else board[r_p][c_p]
            
            # Find a dead char that passes constraints
            chosen_char = None
            for char in dead_chars:
                if char == old_char: continue
                if self._is_rare_limited(board, char, depth): continue
                if self._is_abundance_limited(board, char, board_format=board_format, depth=depth): continue
                if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, char, r_p, c_p, f_p, depth=depth):
                    continue
                chosen_char = char
                break
                
            if not chosen_char:
                continue
                
            # Perform replacement
            if depth > 1: board[f_p][r_p][c_p] = chosen_char
            else: board[r_p][c_p] = chosen_char
            
            # Re-solve to update word count and heat map
            current_solve = self._solve_board(board, dictionary, (0, 99999), min_word_length, max_depth=effective_depth, store_paths=True, use_added_words=use_added_words)
            current_count = len(current_solve)
            
            # Rebuild heat map for remaining steps
            coord_freqs.clear()
            for w, path in current_solve.items():
                for node in path:
                    coord_freqs[node] = coord_freqs.get(node, 0) + 1
                    
            if current_count <= max_words:
                print(f"[BoardGen] ✅ DECIMATION SUCCESSFUL: Hit {current_count} words.")
                break
        return board

    def _perform_rescue_sweep(self, board, rows, cols, depth, dictionary, min_word_length, min_words, max_words, excluded, difficulty, rescue_depth=12, protected_path=None, is_checkerboard=False, board_format="Normal", use_added_words=False):
        """
        Iterative Optimization (IO) sweep:
        - Medium word counts on NWL/CSW (200-300, 300-400): Checkerboard IO first so only alternating
          positions ((f+r+c)%2 == 0) are optimized while preserving base letters on the remaining half.
        - Larger word counts (400-500, 500+, +AW, or fallback if Checkerboard IO falls short): Full-Board IO
          across all non-protected positions, cycling through the full alphabet A-Z.
        """
        import time
        start_time = time.time()

        # Flatten protected cells
        protected_cells = set()
        if protected_path:
            for cell in protected_path:
                if isinstance(cell, (list, tuple)):
                    protected_cells.add(tuple(cell))

        all_positions = []
        checkerboard_positions = []
        other_positions = []
        for f in range(depth):
            for r in range(rows):
                for c in range(cols):
                    pos = (f, r, c) if depth > 1 else (r, c)
                    if pos not in excluded and pos not in protected_cells:
                        all_positions.append(pos)
                        parity = (f + r + c) % 2 if depth > 1 else (r + c) % 2
                        if parity == 0:
                            checkerboard_positions.append(pos)
                        else:
                            other_positions.append(pos)

        effective_rescue_depth = min(rescue_depth, max(10, min_word_length + 4), 12)
        norm_diff_base = _normalize_difficulty_base(difficulty)
        use_hard_word_io = norm_diff_base in ("Medium", "Hard")
        hard_set = set()
        use_tally_io = False
        is_word_hard_fn = None
        if use_hard_word_io:
            try:
                from tally_divisions import is_tally_divisions_enabled, is_word_hard_by_tally
                use_tally_io = is_tally_divisions_enabled()
                if use_tally_io:
                    is_word_hard_fn = is_word_hard_by_tally
                else:
                    core_dict = str(dictionary).upper().split("+")[0].strip()
                    if core_dict in ("AW", "ADDED_WORDS", "ALL", ""):
                        core_dict = "NWL"
                    hard_set = self._get_difficulty_set(core_dict) or set()
            except Exception:
                use_hard_word_io = False

        def _score_solve(word_dict):
            cnt = len(word_dict)
            if not use_hard_word_io:
                return (min(cnt, min_words), 0, cnt)
            if use_tally_io and is_word_hard_fn:
                h_cnt = sum(1 for w in word_dict if is_word_hard_fn(w))
            else:
                h_cnt = sum(1 for w in word_dict if w in hard_set)
            return (min(cnt, min_words), h_cnt, cnt)

        current_solve = self._solve_board(board, dictionary, (0, 99999), min_word_length, max_depth=effective_rescue_depth, store_paths=False, use_added_words=use_added_words)
        current_count = len(current_solve)
        current_score = _score_solve(current_solve)
        if current_count >= min_words:
            return board

        is_medium_nwl_csw = (not use_added_words) and (200 <= min_words <= 300)
        time_budget = 2.5 if is_medium_nwl_csw else 3.5

        random.shuffle(checkerboard_positions)
        random.shuffle(other_positions)
        ordered_positions = (checkerboard_positions + other_positions) if is_medium_nwl_csw else (checkerboard_positions + other_positions)
        if not is_medium_nwl_csw:
            random.shuffle(all_positions)
            ordered_positions = all_positions

        mode_label = "Checkerboard IO" if is_medium_nwl_csw else "Full-Board IO"
        dict_label = ("TallyDiv" if use_tally_io else "Unique") if use_hard_word_io else "FullDict"
        print(f"[BoardGen] 🆘 RESCUE {mode_label} ({dict_label}) START (Current: {current_count}, Target: {min_words}-{max_words})")

        alphabet_order = list("ETAOINSHRDLCUMWFGYPBVKJXQZ")
        for idx, pos in enumerate(ordered_positions):
            if time.time() - start_time > time_budget:
                break
            # If medium Checkerboard IO already hit target on alternating cells, stop before touching the other half
            if is_medium_nwl_csw and idx >= len(checkerboard_positions) and current_count >= min_words:
                break
            time.sleep(0.002)  # Micro-yield GIL to keep web server threads responsive
            f_p, r_p, c_p = (pos[0], pos[1], pos[2]) if depth > 1 else (0, pos[0], pos[1])
            old_char = board[f_p][r_p][c_p] if depth > 1 else board[r_p][c_p]
            best_char, best_score, best_count = old_char, current_score, current_count
            test_chars = alphabet_order
            if is_checkerboard:
                target_is_vowel = (f_p + r_p + c_p) % 2 != 0 if depth > 1 else (r_p + c_p) % 2 != 0
                if target_is_vowel:
                    test_chars = [c for c in test_chars if self._is_vowel(c)]
                else:
                    test_chars = [c for c in test_chars if not self._is_vowel(c)]
            for char in test_chars:
                if time.time() - start_time > time_budget:
                    break
                if char == old_char:
                    continue
                if difficulty in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, char, r_p, c_p, f_p, depth=depth):
                    continue
                if self._is_abundance_limited(board, char, board_format=board_format, depth=depth):
                    continue
                if depth > 1:
                    board[f_p][r_p][c_p] = char
                else:
                    board[r_p][c_p] = char

                # Solve (capped depth for speed and low GIL contention)
                res = self._solve_board(board, dictionary, (0, 99999), min_word_length, max_depth=effective_rescue_depth, store_paths=False, use_added_words=use_added_words)
                new_count = len(res)
                if new_count <= max_words:
                    cand_score = _score_solve(res)
                    if cand_score > best_score:
                        best_score, best_char, best_count = cand_score, char, new_count
                if best_count >= min_words and not use_hard_word_io:
                    break
            if depth > 1:
                board[f_p][r_p][c_p] = best_char
            else:
                board[r_p][c_p] = best_char
            current_score = best_score
            current_count = best_count
            if current_count >= min_words:
                print(f"[BoardGen] ✅ RESCUE {mode_label} ({dict_label}) SUCCESSFUL: Hit {current_count} words.")
                break
        if is_checkerboard and not self._is_checkerboard_layout(board, depth=depth):
            self._verify_checkerboard_safeguard(board)
        return board

    def _apply_io_b_uniqueness_optimization(self, board, rows, cols, dictionary, excluded_cells, min_word_length, depth=1, difficulty="Medium", max_words=200, is_checkerboard=False, min_words=0, use_added_words=False):
        """
        USER MANDATE: Stage 2 of 200+ Optimization. 
        Implements specific "IO and B" checkerboard where:
        B (Base) = (r+c)%2 == 1 -> Preserved letters from Base Board
        IO (Optimized) = (r+c)%2 == 0 -> Recalculated for Maximum Unique Words
        """
        import time
        import random
        
        unique_set = self._get_difficulty_set(dictionary)
        if not unique_set:
            print("[BoardGen] !! Stage 2 Skip: Unique set empty.")
            return board

        # Check if the board is already compliant before doing expensive Stage 2 optimization
        try:
            initial_solve = self._solve_board(
                board, dictionary, (0, 99999), min_word_length, max_depth=12 if rows * cols >= 35 else 25, store_paths=False, timeout=2.0, use_added_words=use_added_words
            )
            initial_count = len(initial_solve)
            initial_ratio = self.get_uniqueness_ratio(board, list(initial_solve.keys()), rows, cols, dictionary, depth)
            min_ratio, max_ratio = self._get_uniqueness_range(difficulty, rows, cols, dictionary, depth, min_word_length=min_word_length)
            
            if min_words <= initial_count <= max_words and min_ratio <= initial_ratio <= max_ratio:
                print(f"[BoardGen] Board is already compliant (Count={initial_count}, Ratio={initial_ratio:.2f}). Skipping Stage 2 Uniqueness Optimization.")
                return board
        except Exception as e:
            print(f"[BoardGen] Warning during initial check: {e}")
            
        print(f"[BoardGen] Stage 2 starting for {rows}x{cols} ({dictionary})")
        start_time = time.time()
        
        # 1. Identify IO positions (even parity sum)
        io_positions = []
        if depth > 1:
            for f in range(depth):
                for r in range(rows):
                    for c in range(cols):
                        if (f + r + c) % 2 == 0 and (f, r, c) not in excluded_cells:
                            io_positions.append((f, r, c))
        else:
            for r in range(rows):
                for c in range(cols):
                    if (r + c) % 2 == 0 and (r, c) not in excluded_cells:
                        io_positions.append((r, c))
        
        # User Requirement: Process positions sequentially
        random.shuffle(io_positions)
        
        # Solve depth optimization
        base_depth = 6 if (rows * cols >= 35) else 12
        solve_depth = max(min_word_length + 1, base_depth)
        timeout_cell = 0.05 if (rows * cols >= 35) else 0.15
        
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        
        for idx, pos in enumerate(io_positions):
            # Global timeout check (Stage 2 shouldn't exceed 5s)
            if time.time() - start_time > 5:
                print(f"[BoardGen] !! Stage 2 Global Timeout. Stopping at cell {idx}/{len(io_positions)}.")
                break
                
            if depth > 1: f_t, r_t, c_t = pos
            else: r_t, c_t = pos; f_t = 0
            
            orig_char = board[f_t][r_t][c_t] if depth > 1 else board[r_t][c_t]
            best_char = orig_char
            max_score = -1
            is_easy = (str(difficulty).lower() == "easy")
            
            # Solve for each letter to pick the winning candidate
            if is_checkerboard:
                target_is_vowel = (f_t + r_t + c_t) % 2 != 0 if depth > 1 else (r_t + c_t) % 2 != 0
                test_alphabet = list(VOWELS) if target_is_vowel else list(CONSONANTS)
            else:
                test_alphabet = alphabet
            
            for char in test_alphabet:
                # USER REQUEST: Max 1 rare letter and Max 3 total rares
                if self._is_rare_limited(board, char, depth):
                    # Allow if it's the SAME letter we are already testing (no increase)
                    if char != (board[f_t][r_t][c_t] if depth > 1 else board[r_t][c_t]):
                        continue

                if depth > 1: board[f_t][r_t][c_t] = char
                else: board[r_t][c_t] = char
                
                try:
                    all_found = self._solve_board(
                        board, dictionary, (0, 99999), min_word_length, 
                        max_depth=solve_depth, store_paths=False, timeout=timeout_cell, use_added_words=use_added_words
                    )
                    from word_validator import word_validator
                    total_w = len(all_found)
                    unique_w = sum(1 for w in all_found if w in unique_set)
                    
                    # USER REQUEST: Total word count compliance.
                    # We prioritize density/uniqueness but STERNLY penalize overshooting max_words (ceiling).
                    if is_easy:
                        # Maximize common words and heavily penalize unique words that affect the ratio
                        use_5plus_only = depth == 1 and ((rows == 4 and cols == 4) or (rows == 4 and cols == 6) or (rows == 6 and cols == 4))
                        unique_to_penalize = sum(1 for w in all_found if len(w) >= 5 and ((w in unique_set) or (use_added_words and w in word_validator.added_words))) if use_5plus_only else unique_w
                        score = total_w - unique_w - (unique_to_penalize * 50)
                    else:
                        score = unique_w
                    
                    if total_w > max_words:
                        # Draconian penalty for every word over the limit to keep density in check during Stage 2
                        # User Request: "also above it as well" - we must ensure we don't overshoot.
                        score -= (total_w - max_words) * 1000
                except Exception:
                    score = 0
                    
                if score > max_score:
                    max_score = score
                    best_char = char
            
            # Set the winning letter for this IO position
            if depth > 1: board[f_t][r_t][c_t] = best_char
            else: board[r_t][c_t] = best_char
            
            if (idx + 1) % 4 == 0 or idx == len(io_positions) - 1:
                print(f"[BoardGen] Stage 2 Progress: {idx+1}/{len(io_positions)} IO tiles optimized.")
                
        print(f"[BoardGen] Stage 2 Complete in {time.time() - start_time:.2f}s.")
        return board

    def _create_either_or_board(self, rows, cols, weights):
        """Create a board where some tiles contain two letters (e.g. L/T)."""
        board = self._create_normal_board(rows, cols, weights)

        # Determine number of Either/Or tiles (User Request: Exactly one per board)
        count = 1

        # Pick positions
        cells = [(r, c) for r in range(rows) for c in range(cols)]
        random.shuffle(cells)

        for i in range(count):
            r, c = cells[i]
            orig = board[r][c]
            
            # ENSURE: One vowel, one consonant
            is_orig_vowel = self._is_vowel(orig)
            if is_orig_vowel:
                # Pick other from consonants
                others = [l for l in self.letters if not self._is_vowel(l)]
            else:
                # Pick other from vowels
                others = [l for l in self.letters if self._is_vowel(l)]
            
            other_weights = [weights[self.letters.index(l)] for l in others]
            other = random.choices(others, weights=other_weights, k=1)[0]

            # Store as "L/T"
            pair = sorted([orig, other])
            board[r][c] = f"{pair[0]}/{pair[1]}"

        return board

    def _apply_mania_to_board(self, board, mania_letter, exclude_cells, is_checkerboard=False, difficulty="Medium", depth=1):
        """
        Fill board with the mania letter.
        For rare letters (Q, Z, J, X, K), let a minimum of 1/5 (20%) of all letters on the board be the abundant letter.
        For more common letters, let 1/3 (33.3%) of all letters on the board be the abundant letter.
        """
        if not mania_letter or len(mania_letter) != 1:
            print(f"[BoardGen] Mania: INVALID letter '{mania_letter}', skipping abundance")
            return

        is_3d = len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
        depth_val = len(board) if is_3d else depth
        rows, cols = (len(board[0]), len(board[0][0])) if is_3d else (len(board), len(board[0]))
        total_cells = rows * cols * depth_val
        norm_diff = _normalize_difficulty_base(difficulty)

        # Determine mania type
        is_mania_vowel = self._is_vowel(mania_letter)

        # Determine target ratio based on letter rarity (Common vs Uncommon)
        # User Mandate:
        # Uncommon letters: 20% of all letters on all uncommon-letter-manias should be on the board
        # Common letters: 33%
        UNCOMMON_MANIA_LETTERS = {'Q', 'Z', 'J', 'X', 'K'}
        if mania_letter.upper() in UNCOMMON_MANIA_LETTERS:
            target_ratio = 0.20
        else:
            target_ratio = 0.33
            
        target_count = max(2, round(total_cells * target_ratio))

        if is_3d:
            current_count = sum(1 for f in range(depth_val) for r in range(rows) for c in range(cols) if board[f][r][c] == mania_letter)
        else:
            current_count = sum(1 for r in range(rows) for c in range(cols) if board[r][c] == mania_letter)
        needed = target_count - current_count

        if needed <= 0:
            return

        all_positions = []
        if is_3d:
            for f in range(depth_val):
                for r in range(rows):
                    for c in range(cols):
                        if (f, r, c) in exclude_cells:
                            continue
                        if "/" in str(board[f][r][c]):
                            continue
                        if board[f][r][c] == mania_letter:
                            continue
                        if is_checkerboard:
                            is_cell_vowel_expected = (f + r + c) % 2 != 0
                            if is_mania_vowel != is_cell_vowel_expected:
                                continue
                        all_positions.append((f, r, c))
        else:
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in exclude_cells:
                        continue
                    if "/" in str(board[r][c]):
                        continue
                    if board[r][c] == mania_letter:
                        continue
                    if is_checkerboard:
                        is_cell_vowel_expected = (r + c) % 2 != 0
                        if is_mania_vowel != is_cell_vowel_expected:
                            continue
                    all_positions.append((r, c))

        # If strict exclusions left fewer positions than needed, expand to any non-slash, non-mania positions
        if len(all_positions) < needed:
            if is_3d:
                for f in range(depth_val):
                    for r in range(rows):
                        for c in range(cols):
                            pos = (f, r, c)
                            if pos not in all_positions and "/" not in str(board[f][r][c]) and board[f][r][c] != mania_letter:
                                all_positions.append(pos)
            else:
                for r in range(rows):
                    for c in range(cols):
                        pos = (r, c)
                        if pos not in all_positions and "/" not in str(board[r][c]) and board[r][c] != mania_letter:
                            all_positions.append(pos)

        random.shuffle(all_positions)

        filled = 0
        skipped_positions = []
        for pos in all_positions:
            if filled >= needed:
                break
            if is_3d:
                f_p, r_p, c_p = pos
            else:
                f_p, r_p, c_p = 0, pos[0], pos[1]

            if norm_diff in ["Medium", "Hard"] and self._is_creating_forbidden_sequence(board, mania_letter, r_p, c_p, f_p, depth=depth_val):
                skipped_positions.append(pos)
                continue

            if is_3d:
                board[f_p][r_p][c_p] = mania_letter
            else:
                board[r_p][c_p] = mania_letter
            filled += 1

        # Fallback: if filled < needed because forbidden sequence checks skipped cells, place in skipped_positions anyway
        # so target count is reached, and let _guarantee_no_ing break any ING safely without touching mania letter
        if filled < needed and skipped_positions:
            for pos in skipped_positions:
                if filled >= needed:
                    break
                if is_3d:
                    board[pos[0]][pos[1]][pos[2]] = mania_letter
                else:
                    board[pos[0]][pos[1]] = mania_letter
                filled += 1

        if norm_diff in ["Medium", "Hard"] and self._has_ing_sequence(board, depth_val):
            self._guarantee_no_ing(board, depth_val, protected_positions=None, mania_letter=mania_letter)

        # Final abundance safeguard
        if is_3d:
            final_cnt = sum(1 for f in range(depth_val) for r in range(rows) for c in range(cols) if board[f][r][c] == mania_letter)
        else:
            final_cnt = sum(1 for r in range(rows) for c in range(cols) if board[r][c] == mania_letter)
        if final_cnt < target_count:
            for r in range(rows):
                for c in range(cols):
                    if final_cnt >= target_count:
                        break
                    if is_3d:
                        for f in range(depth_val):
                            if final_cnt >= target_count:
                                break
                            if board[f][r][c] != mania_letter and "/" not in str(board[f][r][c]):
                                board[f][r][c] = mania_letter
                                final_cnt += 1
                    else:
                        if board[r][c] != mania_letter and "/" not in str(board[r][c]):
                            board[r][c] = mania_letter
                            final_cnt += 1
            if norm_diff in ["Medium", "Hard"] and self._has_ing_sequence(board, depth_val):
                self._guarantee_no_ing(board, depth_val, protected_positions=None, mania_letter=mania_letter)

    def _embed_bonus_word(self, board, bonus_word, is_checkerboard=False):
        """Embed bonus word using backtracking to find a valid path.
        Returns the path (list of cells) if successful, else None."""
        rows, cols = len(board), len(board[0])

        # Pre-process word to treat 'QU' as a single unit
        processed_word = []
        i = 0
        while i < len(bonus_word):
            if i < len(bonus_word) - 1 and bonus_word[i : i + 2].upper() == "QU":
                processed_word.append("Q")
                i += 2
            else:
                processed_word.append(bonus_word[i].upper())
                i += 1

        word_len = len(processed_word)

        # Proceed with embedding (Checkerboard will use backtracking that respects C/V alternating pattern)

        # Pre-calculate C/V status for each letter in word
        word_vowel_map = [self._is_vowel(letter) for letter in processed_word]

        # Create list of all cells and shuffle for randomness
        start_cells = [(r, c) for r in range(rows) for c in range(cols)]
        random.shuffle(start_cells)

        def get_valid_neighbors(r, c, visited):
            neighbors = []
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                        neighbors.append((nr, nc))
            random.shuffle(neighbors)  # Randomize direction
            return neighbors

        def backtrack(current_path):
            if len(current_path) == word_len:
                return current_path

            idx = len(current_path)
            r, c = current_path[-1]
            visited = set(current_path)

            for nr, nc in get_valid_neighbors(r, c, visited):
                # If checkerboard, the next cell (nr, nc) must match the type of processed_word[idx]
                if is_checkerboard:
                    is_expected_vowel = (nr + nc) % 2 != 0
                    if word_vowel_map[idx] != is_expected_vowel:
                        continue

                result = backtrack(current_path + [(nr, nc)])
                if result:
                    return result
            return None

        # Try to find a path from any random starting cell
        # Filter starts based on checkerboard if needed
        possible_starts = []
        for r in range(rows):
            for c in range(cols):
                if is_checkerboard:
                    is_expected_vowel = (r + c) % 2 != 0
                    if word_vowel_map[0] == is_expected_vowel:
                        possible_starts.append((r, c))
                else:
                    possible_starts.append((r, c))

        random.shuffle(possible_starts)

        import time

        for start_r, start_c in possible_starts:
            path = backtrack([(start_r, start_c)])
            if path:
                # Embed the processed letters
                for i, (r, c) in enumerate(path):
                    board[r][c] = processed_word[i]
                return path

        return None

    def _has_either_or_ambiguity(self, board, dictionary, use_added_words=False):
        """Check if any path in the board passing through the E/O tile could represent two different valid words."""
        import time as _time
        _ambig_deadline = _time.time() + 0.5  # Hard 500ms cap — never stall board generation
        is_3d = len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
        depth_val = len(board) if is_3d else 1
        rows, cols = (len(board[0]), len(board[0][0])) if is_3d else (len(board), len(board[0]))
        
        eo_pos = None
        if is_3d:
            for f in range(depth_val):
                for r in range(rows):
                    for c in range(cols):
                        if "/" in str(board[f][r][c]):
                            eo_pos = (f, r, c)
                            break
                    if eo_pos: break
                if eo_pos: break
        else:
            for r in range(rows):
                for c in range(cols):
                    if "/" in str(board[r][c]):
                        eo_pos = (r, c)
                        break
                if eo_pos: break
        
        if not eo_pos:
            return False

        def dfs_check(f, r, c, visited, word_so_far):
            if _time.time() > _ambig_deadline:
                return False  # Timed out — treat as no ambiguity to unblock generation
            # word_so_far is a list of lists of possible letters at each step
            # e.g. [['E'], ['L', 'T'], ['U'], ['D'], ['E']]

            # Convert to possible words
            from itertools import product

            possible_words = ["".join(p) for p in product(*word_so_far)]

            # Optimization: If no tile so far has multiple letters, ambiguity is impossible
            has_multi = any(len(l) > 1 for l in word_so_far)

            if has_multi:
                valid_words = [w for w in possible_words if word_validator.is_valid_word(w, dictionary, use_added_words=use_added_words)]
                if len(valid_words) > 1:
                    # Ambiguity detected!
                    return True

            # Pruning: if NO possible word is a valid prefix, stop
            if not any(word_validator.has_valid_prefix(w, dictionary, use_added_words=use_added_words) for w in possible_words):
                return False

            # Geographic Pruning: If we can't reach eo_pos within the remaining steps, stop.
            if is_3d:
                ef, er, ec = eo_pos
                dist = max(abs(f - ef), abs(r - er), abs(c - ec))
                # For cube, dist might be different, but 3 is a safe upper bound on a small cube
                if dist > 3: dist = 1 # Approximation
            else:
                er, ec = eo_pos
                dist = max(abs(r - er), abs(c - ec))
            
            remaining_steps = 8 - len(word_so_far)
            if dist > remaining_steps:
                return False

            # Continue
            neighbors = []
            if is_3d:
                neighbors = self._get_cube_neighbors(f, r, c)
            else:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0: continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            neighbors.append((0, nr, nc))

            for nf, nr, nc in neighbors:
                if (nf, nr, nc) not in visited:
                    cell = board[nf][nr][nc] if is_3d else board[nr][nc]
                    letters = cell.split("/") if "/" in cell else [cell]
                    if dfs_check(nf, nr, nc, visited | {(nf, nr, nc)}, word_so_far + [letters]):
                        return True
            return False

        # iterate over all cells
        if is_3d:
            for fi in range(depth_val):
                for ri in range(rows):
                    for ci in range(cols):
                        if _time.time() > _ambig_deadline:
                            return False
                        cell = board[fi][ri][ci]
                        letters = cell.split("/") if "/" in cell else [cell]
                        if dfs_check(fi, ri, ci, {(fi, ri, ci)}, [letters]):
                            return True
        else:
            for ri in range(rows):
                for ci in range(cols):
                    if _time.time() > _ambig_deadline:
                        return False
                    cell = board[ri][ci]
                    letters = cell.split("/") if "/" in cell else [cell]
                    if dfs_check(0, ri, ci, {(0, ri, ci)}, [letters]):
                        return True
        return False

    def _solve_board(
        self, board, dictionary="NWL", word_count_range=(0, 99999), min_word_length=3, max_depth=12, store_paths=True, timeout=10.0, must_include=None, bonus_cell=None, use_added_words=None
    ):
        """Find all valid words on the board using high-speed node-based DFS traversal."""
        d_upper = str(dictionary).upper()
        is_aw_requested = (
            use_added_words is True
            or "+ AW" in d_upper
            or "+AW" in d_upper
            or d_upper in ["AW", "ADDED_WORDS", "ALL"]
            or (use_added_words is None and bool(use_added_words_ctx.get()))
        )
        if "+ AW" in d_upper or "+AW" in d_upper:
            d_upper = d_upper.split("+")[0].strip()
        val_ctx = is_aw_requested
        from word_validator import word_validator

        if is_aw_requested and d_upper in ["NWL", "CSW"]:
            # Recurse and combine
            base_words = self._solve_board(board, d_upper, word_count_range, min_word_length, max_depth, store_paths, timeout, must_include, bonus_cell, use_added_words=False)
            added_words = self._solve_board(board, "_ONLY_ADDED_", word_count_range, min_word_length, max_depth, store_paths, timeout, must_include, bonus_cell, use_added_words=False)
            for w, p in added_words.items():
                if w not in base_words:
                    base_words[w] = p
            return base_words

        if d_upper in ["AW", "ADDED_WORDS"]:
            word_validator.ensure_csw_loaded()
            csw_words = self._solve_board(board, "CSW", word_count_range, min_word_length, max_depth, store_paths, timeout, must_include, bonus_cell, use_added_words=False)
            added_words = self._solve_board(board, "_ONLY_ADDED_", word_count_range, min_word_length, max_depth, store_paths, timeout, must_include, bonus_cell, use_added_words=False)
            for w, p in added_words.items():
                if w not in csw_words:
                    csw_words[w] = p
            return csw_words

        if min_word_length is None:
            min_word_length = 3
        else:
            try:
                min_word_length = int(min_word_length)
            except:
                min_word_length = 3

        # Support 3D detect
        is_3d = len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
        depth_val = len(board) if is_3d else 1

        if is_3d:
            rows, cols = len(board[0]), len(board[0][0])
        else:
            rows, cols = len(board), len(board[0])

        found_words = {}  # {word: path_sample}

        # Collect all bonus coordinates
        bonus_coords = set()
        if bonus_cell:
            if isinstance(bonus_cell, dict):
                bonus_coords.add((int(bonus_cell.get('f', -1)), int(bonus_cell.get('r', 0)), int(bonus_cell.get('c', 0))))
            elif isinstance(bonus_cell, (list, tuple)):
                if len(bonus_cell) == 3: bonus_coords.add((int(bonus_cell[0]), int(bonus_cell[1]), int(bonus_cell[2])))
                else: bonus_coords.add((-1, int(bonus_cell[0]), int(bonus_cell[1])))
        
        # Collect Either/Or coordinates
        for f in range(depth_val):
            for r in range(rows):
                for c in range(cols):
                    cell = board[f][r][c] if depth_val > 1 else board[r][c]
                    if '/' in cell:
                        bonus_coords.add((f if depth_val > 1 else -1, r, c))

        found_words_uses_bonus = {}  # {word: bool}

        # High-speed visitor tracking
        if depth_val == 1:
            visited = [[False for _ in range(cols)] for _ in range(rows)]
            is_bonus_cell = [[(( -1, ri, ci) in bonus_coords) for ci in range(cols)] for ri in range(rows)]
            pre_split_board = [[ (['Q' if opt.upper() == 'QU' else opt for opt in (board[ri][ci].split("/") if "/" in board[ri][ci] else [board[ri][ci]])]) for ci in range(cols)] for ri in range(rows)]
        else:
            visited = [[[False for _ in range(depth_val)] for _ in range(cols)] for _ in range(rows)]
            is_bonus_cell = [[[((fi, ri, ci) in bonus_coords) for ci in range(cols)] for ri in range(rows)] for fi in range(depth_val)]
            pre_split_board = [[[ (['Q' if opt.upper() == 'QU' else opt for opt in (board[fi][ri][ci].split("/") if "/" in board[fi][ri][ci] else [board[fi][ri][ci]])]) for ci in range(cols)] for ri in range(rows)] for fi in range(depth_val)]

        import time

        solver_start_time = time.time()
        solver_timeout = timeout  # Configurable timeout for board solving

        # --- PRE-LOAD TRIE ROOT ---
        # SYNC: Ensure tries are current with 'Added Words' toggle and file state
        from word_validator import word_validator
        word_validator.get_use_added_words()

        
        d_upper = str(dictionary).upper()
        if d_upper in ["UNIQUECSW", "CSW"]:
            word_validator.ensure_csw_loaded()
            
        if d_upper == "UNIQUENWL":
            trie_root = word_validator.unique_nwl_trie
        elif d_upper == "UNIQUECSW":
            trie_root = word_validator.unique_csw_trie
        elif d_upper == "CSW":
            trie_root = word_validator.csw_trie
        elif d_upper == "AW" or d_upper == "ADDED_WORDS" or d_upper == "_ONLY_ADDED_":
            trie_root = word_validator.added_trie
        else:
            trie_root = word_validator.nwl_trie

        if not store_paths:
            def dfs_no_path(f, r, c, current_d, current_word, current_node, uses_target=False, uses_bonus=False):
                if current_d > max_depth:
                    return

                # HARD TIMEOUT: Stop searching if we've spent too long solving (Safety for 6x8 dense boards)
                if time.time() - solver_start_time > solver_timeout:
                    return

                letters = pre_split_board[f][r][c] if depth_val > 1 else pre_split_board[r][c]
                new_uses_bonus = uses_bonus or (is_bonus_cell[f][r][c] if depth_val > 1 else is_bonus_cell[r][c])

                for char in letters:
                    next_node = current_node.children.get(char)
                    if not next_node:
                        continue

                    new_word = current_word + char
                    new_uses_target = uses_target or (must_include and (f, r, c) == (must_include[0] if len(must_include)==3 else 0, must_include[-2], must_include[-1]))

                    if len(new_word) >= min_word_length and next_node.is_word:
                        if not val_ctx and d_upper != "_ONLY_ADDED_" and new_word in word_validator.added_words and not word_validator.is_valid_word_authoritative(new_word):
                            pass
                        elif not must_include or new_uses_target:
                            if new_word not in found_words:
                                found_words[new_word] = True
                                found_words_uses_bonus[new_word] = new_uses_bonus
                                if len(found_words) > 1500:
                                    return
                            elif new_uses_bonus and not found_words_uses_bonus.get(new_word, False):
                                found_words_uses_bonus[new_word] = True

                    if len(new_word) < max_depth:
                        if depth_val == 1:
                            visited[r][c] = True
                            for dr in [-1, 0, 1]:
                                for dc in [-1, 0, 1]:
                                    if dr == 0 and dc == 0: continue
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                                        dfs_no_path(0, nr, nc, current_d + 1, new_word, next_node, new_uses_target, new_uses_bonus)
                            visited[r][c] = False
                        else:
                            visited[r][c][f] = True
                            for nf, nr, nc in self._get_cube_neighbors(f, r, c):
                                if not visited[nr][nc][nf]:
                                    dfs_no_path(nf, nr, nc, current_d + 1, new_word, next_node, new_uses_target, new_uses_bonus)
                            visited[r][c][f] = False

                    if char == "Q":
                        u_node = next_node.children.get("U")
                        if u_node:
                            q_word = current_word + "QU"
                            if len(q_word) >= min_word_length and u_node.is_word:
                                if not val_ctx and q_word in word_validator.added_words and not word_validator.is_valid_word_authoritative(q_word):
                                    pass
                                elif q_word not in found_words:
                                    found_words[q_word] = True
                                    found_words_uses_bonus[q_word] = new_uses_bonus
                                elif new_uses_bonus and not found_words_uses_bonus.get(q_word, False):
                                    found_words_uses_bonus[q_word] = True

                            if len(q_word) < max_depth:
                                if depth_val == 1:
                                    visited[r][c] = True
                                    for dr in [-1, 0, 1]:
                                        for dc in [-1, 0, 1]:
                                            if dr == 0 and dc == 0: continue
                                            nr, nc = r + dr, c + dc
                                            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                                                dfs_no_path(0, nr, nc, current_d + 1, q_word, u_node, new_uses_target, new_uses_bonus)
                                    visited[r][c] = False
                                else:
                                    visited[r][c][f] = True
                                    for nf, nr, nc in self._get_cube_neighbors(f, r, c):
                                        if not visited[nr][nc][nf]:
                                            dfs_no_path(nf, nr, nc, current_d + 1, q_word, u_node, new_uses_target, new_uses_bonus)
                                    visited[r][c][f] = False
        else:
            def dfs(f, r, c, current_d, current_word, current_node, current_path, uses_target=False, uses_bonus=False):
                if current_d > max_depth:
                    return

                # HARD TIMEOUT: Stop searching if we've spent too long solving (Safety for 6x8 dense boards)
                if time.time() - solver_start_time > solver_timeout:
                    return

                letters = pre_split_board[f][r][c] if depth_val > 1 else pre_split_board[r][c]
                new_uses_bonus = uses_bonus or (is_bonus_cell[f][r][c] if depth_val > 1 else is_bonus_cell[r][c])

                for char in letters:
                    next_node = current_node.children.get(char)
                    if not next_node:
                        continue

                    new_word = current_word + char
                    new_path = current_path + ([(f, r, c)] if depth_val > 1 else [(r, c)])
                    
                    new_uses_target = uses_target or (must_include and (f, r, c) == (must_include[0] if len(must_include)==3 else 0, must_include[-2], must_include[-1]))

                    if len(new_word) >= min_word_length and next_node.is_word:
                        if not val_ctx and d_upper != "_ONLY_ADDED_" and new_word in word_validator.added_words and not word_validator.is_valid_word_authoritative(new_word):
                            pass
                        elif not must_include or new_uses_target:
                            if new_word not in found_words:
                                found_words[new_word] = new_path
                                found_words_uses_bonus[new_word] = new_uses_bonus
                                if len(found_words) > 1500:
                                    return
                            elif new_uses_bonus and not found_words_uses_bonus.get(new_word, False):
                                found_words[new_word] = new_path
                                found_words_uses_bonus[new_word] = True

                    if len(new_word) < max_depth:
                        if depth_val == 1:
                            visited[r][c] = True
                            for dr in [-1, 0, 1]:
                                for dc in [-1, 0, 1]:
                                    if dr == 0 and dc == 0: continue
                                    nr, nc = r + dr, c + dc
                                    if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                                        dfs(0, nr, nc, current_d + 1, new_word, next_node, new_path, new_uses_target, new_uses_bonus)
                            visited[r][c] = False
                        else:
                            visited[r][c][f] = True
                            for nf, nr, nc in self._get_cube_neighbors(f, r, c):
                                if not visited[nr][nc][nf]:
                                    dfs(nf, nr, nc, current_d + 1, new_word, next_node, new_path, new_uses_target, new_uses_bonus)
                            visited[r][c][f] = False

                    if char == "Q":
                        u_node = next_node.children.get("U")
                        if u_node:
                            q_word = current_word + "QU"
                            if len(q_word) >= min_word_length and u_node.is_word:
                                if not val_ctx and q_word in word_validator.added_words and not word_validator.is_valid_word_authoritative(q_word):
                                    pass
                                elif q_word not in found_words:
                                    found_words[q_word] = new_path
                                    found_words_uses_bonus[q_word] = new_uses_bonus
                                elif new_uses_bonus and not found_words_uses_bonus.get(q_word, False):
                                    found_words[q_word] = new_path
                                    found_words_uses_bonus[q_word] = True

                            if len(q_word) < max_depth:
                                if depth_val == 1:
                                    visited[r][c] = True
                                    for dr in [-1, 0, 1]:
                                        for dc in [-1, 0, 1]:
                                            if dr == 0 and dc == 0: continue
                                            nr, nc = r + dr, c + dc
                                            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                                                dfs(0, nr, nc, current_d + 1, q_word, u_node, new_path, new_uses_target, new_uses_bonus)
                                    visited[r][c] = False
                                else:
                                    visited[r][c][f] = True
                                    for nf, nr, nc in self._get_cube_neighbors(f, r, c):
                                        if not visited[nr][nc][nf]:
                                            dfs(nf, nr, nc, current_d + 1, q_word, u_node, new_path, new_uses_target, new_uses_bonus)
                                    visited[r][c][f] = False

        # Wrapper to handle timeout exception and return partially found words
        try:
            # Start from every cell
            for fi in range(depth_val):
                for ri in range(rows):
                    for ci in range(cols):
                        if solver_timeout and (time.time() - solver_start_time > solver_timeout):
                            break
                        if not store_paths:
                            dfs_no_path(fi, ri, ci, 1, "", trie_root, False, False)
                        else:
                            dfs(fi, ri, ci, 1, "", trie_root, [], False, False)
                    time.sleep(0.002)  # Micro-yield GIL per row so Waitress HTTP threads never starve
        except Exception as e:
            print(f"[Solver] CRITICAL ERROR: {e}")
            
        return found_words

    def complete_solve_board(self, board, dictionary, min_word_length=3, use_added_words=None):
        """
        Exhaustively find ALL valid words on the board without limits.
        Used for background solving during intermission.
        """
        d_upper = str(dictionary).upper()
        from word_validator import word_validator
        
        if use_added_words is None:
            val_ctx = use_added_words_ctx.get()
            if val_ctx is None:
                val_ctx = False
        else:
            val_ctx = use_added_words

        if val_ctx and d_upper in ["NWL", "CSW"]:
            base_words = self.complete_solve_board(board, d_upper, min_word_length, use_added_words=False)
            added_words = self.complete_solve_board(board, "_ONLY_ADDED_", min_word_length, use_added_words=False)
            return sorted(list(set(base_words) | set(added_words)))

        import time

        start_t = time.time()
        # Hard cap for exhaustive search to prevent server lockup on 6x8 dense boards
        solver_timeout = 12.0

        rows, cols = len(board), len(board[0])
        found_words = set()

        print(f"[BoardGen] Complete solver: searching with Trie pruning (max_len=10, timeout={solver_timeout}s)")

        def dfs(r, c, visited, word):
            if time.time() - start_t > solver_timeout:
                return

            # Add word if it's valid and long enough
            # Use cached validator results if possible
            if len(word) >= min_word_length and word_validator.is_valid_word(word, d_upper, use_added_words=val_ctx):
                found_words.add(word)

            # Prune search using Trie/Prefix checking
            if word_validator.has_valid_prefix(word, d_upper, use_added_words=val_ctx):
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            cell_val = str(board[nr][nc])
                            letters = cell_val.split("/") if "/" in cell_val else [cell_val]

                            for char in letters:
                                dfs(nr, nc, visited, word + char)
                                if char == "Q":
                                    dfs(nr, nc, visited, word + "QU")
                            visited.remove((nr, nc))

        for r in range(rows):
            for c in range(cols):
                cell_val = str(board[r][c])
                letters = cell_val.split("/") if "/" in cell_val else [cell_val]
                for char in letters:
                    dfs(r, c, {(r, c)}, char)
                    if char == "Q":
                        dfs(r, c, {(r, c)}, "QU")

        print(
            f"[BoardGen] Complete solver finished: found {len(found_words)} total words in {time.time() - start_t:.2f}s"
        )
        return sorted(list(found_words))

    def is_word_on_board(self, word, board):
        """Check if a word exists on the board (2D or 3D Surface)"""
        if not board or not word:
            return False
        from word_validator import word_validator
        return bool(word_validator.find_word_on_board(board, word))


    def can_word_hit_bonus(self, word, board, bonus_cell):
        """Check if a word can be formed on board such that its path contains bonus_cell"""
        if not bonus_cell:
            return False
        rows, cols = len(board), len(board[0])
        word = word.upper()
        target_r, target_c = tuple(bonus_cell)

        def dfs_find(r, c, index, visited, hit_target):
            # If current cell is target, mark as hit
            if r == target_r and c == target_c:
                hit_target = True

            if index >= len(word):
                return hit_target

            # Check all 8 neighbors
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                        cell_val = str(board[nr][nc]).upper()
                        letters = cell_val.split("/") if "/" in cell_val else [cell_val]

                        for char in letters:
                            match_len = 0
                            if char == "Q":
                                if word.startswith("QU", index):
                                    match_len = 2
                                elif word[index] == "Q":
                                    match_len = 1
                            elif word[index] == char:
                                match_len = 1

                            if match_len > 0:
                                if dfs_find(nr, nc, index + match_len, visited | {(nr, nc)}, hit_target):
                                    return True
            return False

        # Start from every cell
        for r in range(rows):
            for c in range(cols):
                cell_val = str(board[r][c]).upper()
                letters = cell_val.split("/") if "/" in cell_val else [cell_val]
                for char in letters:
                    match_len = 0
                    if char == "Q":
                        if word.startswith("QU"):
                            match_len = 2
                        elif word.startswith("Q"):
                            match_len = 1
                    elif word.startswith(char):
                        match_len = 1
        return False

    def _create_cube_board(self, difficulty="Medium"):
        """Create a 3x3x3 cube board (6 faces, 3x3 each)"""
        weights = self._get_weights(difficulty)
        board = []
        for f in range(6):
            face = [[random.choices(self.letters, weights=weights, k=1)[0] for _ in range(3)] for _ in range(3)]
            board.append(face)
        return board

    def _get_cube_neighbors(self, f, r, c):
        """Standard 8-way adjacency for a 3x3x3 cube surface (Cached)"""
        if self.cube_neighbor_cache and (f, r, c) in self.cube_neighbor_cache:
            return self.cube_neighbor_cache[(f, r, c)]

        # Initialize cache if missing
        if self.cube_neighbor_cache is None:
            self.cube_neighbor_cache = {}
            for _f in range(6):
                for _r in range(3):
                    for _c in range(3):
                        self.cube_neighbor_cache[(_f, _r, _c)] = self._calculate_cube_neighbors_uncached(_f, _r, _c)

        return self.cube_neighbor_cache.get((f, r, c), [])

    def _calculate_cube_neighbors_uncached(self, f, r, c):
        """Internal helper to calculate adjacency on a 6-face cube net."""
        # (face, row, col)
        res = []
        # Intra-face
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < 3 and 0 <= nc < 3:
                    res.append((f, nr, nc))

        # Helper to ensure only valid coords are added from interfaces
        def add_safe(face, row, col):
            if 0 <= face < 6 and 0 <= row < 3 and 0 <= col < 3:
                res.append((face, row, col))

        # Inter-face (Edges and Corners)
        # Face Layout (Standard Net):
        #      [4] (Top)
        #  [2] [0] [3] [1] (Left, Front, Right, Back)
        #      [5] (Bottom)

        # 0 (Front)
        if f == 0:
            if r == 0:  # Top Edge
                add_safe(4, 2, c)
                add_safe(4, 2, c - 1)
                add_safe(4, 2, c + 1)
            if r == 2:  # Bottom Edge
                add_safe(5, 0, c)
                add_safe(5, 0, c - 1)
                add_safe(5, 0, c + 1)
            if c == 0:  # Left Edge
                add_safe(2, r, 2)
                add_safe(2, r - 1, 2)
                add_safe(2, r + 1, 2)
            if c == 2:  # Right Edge
                add_safe(3, r, 0)
                add_safe(3, r - 1, 0)
                add_safe(3, r + 1, 0)

        # 1 (Back)
        elif f == 1:
            if r == 0:  # Top Edge -> Top (4) Top
                add_safe(4, 0, 2 - c)
                add_safe(4, 0, 2 - (c - 1))
                add_safe(4, 0, 2 - (c + 1))
            if r == 2:  # Bottom Edge -> Bottom (5) Bottom
                add_safe(5, 2, 2 - c)
                add_safe(5, 2, 2 - (c - 1))
                add_safe(5, 2, 2 - (c + 1))
            if c == 0:  # Left Edge -> Right (3) Right
                add_safe(3, r, 2)
                add_safe(3, r - 1, 2)
                add_safe(3, r + 1, 2)
            if c == 2:  # Right Edge -> Left (2) Left
                add_safe(2, r, 0)
                add_safe(2, r - 1, 0)
                add_safe(2, r + 1, 0)

        # 2 (Left)
        elif f == 2:
            if r == 0:  # Top Edge -> Top (4) Left
                add_safe(4, c, 0)
                add_safe(4, c - 1, 0)
                add_safe(4, c + 1, 0)
            if r == 2:  # Bottom Edge -> Bottom (5) Left
                add_safe(5, 2 - c, 0)
                add_safe(5, 2 - (c - 1), 0)
                add_safe(5, 2 - (c + 1), 0)
            if c == 0:  # Left Edge -> Back (1) Right
                add_safe(1, r, 2)
                add_safe(1, r - 1, 2)
                add_safe(1, r + 1, 2)
            if c == 2:  # Right Edge -> Front (0) Left
                add_safe(0, r, 0)
                add_safe(0, r - 1, 0)
                add_safe(0, r + 1, 0)

        # 3 (Right)
        elif f == 3:
            if r == 0:  # Top Edge -> Top (4) Right
                add_safe(4, 2 - c, 2)
                add_safe(4, 2 - (c - 1), 2)
                add_safe(4, 2 - (c + 1), 2)
            if r == 2:  # Bottom Edge -> Bottom (5) Right
                add_safe(5, c, 2)
                add_safe(5, c - 1, 2)
                add_safe(5, c + 1, 2)
            if c == 0:  # Left Edge -> Front (0) Right
                add_safe(0, r, 2)
                add_safe(0, r - 1, 2)
                add_safe(0, r + 1, 2)
            if c == 2:  # Right Edge -> Back (1) Left
                add_safe(1, r, 0)
                add_safe(1, r - 1, 0)
                add_safe(1, r + 1, 0)

        # 4 (Top)
        elif f == 4:
            if r == 0:  # Top Edge -> Back (1) Top
                add_safe(1, 0, 2 - c)
                add_safe(1, 0, 2 - (c - 1))
                add_safe(1, 0, 2 - (c + 1))
            if r == 2:  # Bottom Edge -> Front (0) Top
                add_safe(0, 0, c)
                add_safe(0, 0, c - 1)
                add_safe(0, 0, c + 1)
            if c == 0:  # Left Edge -> Left (2) Top
                add_safe(2, 0, r)
                add_safe(2, 0, r - 1)
                add_safe(2, 0, r + 1)
            if c == 2:  # Right Edge -> Right (3) Top
                add_safe(3, 0, 2 - r)
                add_safe(3, 0, 2 - (r - 1))
                add_safe(3, 0, 2 - (r + 1))

        # 5 (Bottom)
        elif f == 5:
            if r == 0:  # Top Edge -> Front (0) Bottom
                add_safe(0, 2, c)
                add_safe(0, 2, c - 1)
                add_safe(0, 2, c + 1)
            if r == 2:  # Bottom Edge -> Back (1) Bottom
                add_safe(1, 2, 2 - c)
                add_safe(1, 2, 2 - (c - 1))
                add_safe(1, 2, 2 - (c + 1))
            if c == 0:  # Left Edge -> Left (2) Bottom
                add_safe(2, 2, 2 - r)
                add_safe(2, 2, 2 - (r - 1))
                add_safe(2, 2, 2 - (r + 1))
            if c == 2:  # Right Edge -> Right (3) Bottom
                add_safe(3, 2, r)
                add_safe(3, 2, r - 1)
                add_safe(3, 2, r + 1)

        # Filter out invalid and duplicates
        clean = []
        seen = set()
        for nf, nr, nc in res:
            if 0 <= nf < 6 and 0 <= nr < 3 and 0 <= nc < 3 and (nf, nr, nc) not in seen and (nf, nr, nc) != (f, r, c):
                clean.append((nf, nr, nc))
                seen.add((nf, nr, nc))
        return clean

    def _count_vowels(self, board):
        v_count = 0
        is_3d = len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
        depth_val = len(board) if is_3d else 1
        rows, cols = (len(board[0]), len(board[0][0])) if is_3d else (len(board), len(board[0]))

        if is_3d:
            for f in range(depth_val):
                for r in range(rows):
                    for c in range(cols):
                        if self._is_vowel(board[f][r][c]):
                            v_count += 1
        else:
            for r in range(rows):
                for c in range(cols):
                    if self._is_vowel(board[r][c]):
                        v_count += 1
        return v_count

    def _verify_checkerboard_safeguard(self, board, weights=None, bonus_cells_set=None):
        """Final check to ensure the board strictly alternates C/V in checkerboard mode."""
        if not board:
            return 0
        if self._is_checkerboard_layout(board):
            return 0
        if weights is None:
            weights = getattr(self, 'weights', [1] * 26)
        v_indices = [self.letters.index(v) for v in VOWELS]
        v_weights = [weights[v_idx] for v_idx in v_indices]
        c_indices = [self.letters.index(c) for c in CONSONANTS]
        c_weights = [weights[c_idx] for c_idx in c_indices]

        # Determine if board is 2D or 3D
        is_3d = isinstance(board[0][0], list)
        repaired = 0
        
        if is_3d:
            depth_val, rows, cols = len(board), len(board[0]), len(board[0][0])
            for f in range(depth_val):
                for r in range(rows):
                    for c in range(cols):
                        if "/" in str(board[f][r][c]): continue
                        expected_vowel = (f + r + c) % 2 != 0
                        current_val = board[f][r][c]
                        is_actual_vowel = self._is_vowel(current_val)
                        if is_actual_vowel != expected_vowel or not current_val:
                            if expected_vowel:
                                board[f][r][c] = random.choices(list(VOWELS), weights=v_weights, k=1)[0]
                            else:
                                board[f][r][c] = random.choices(list(CONSONANTS), weights=c_weights, k=1)[0]
                            repaired += 1
        else:
            rows, cols = len(board), len(board[0])
            for r in range(rows):
                for c in range(cols):
                    if "/" in str(board[r][c]): continue
                    expected_vowel = (r + c) % 2 != 0
                    current_val = board[r][c]
                    is_actual_vowel = self._is_vowel(current_val)
                    # Force repair if it's not a vowel when it should be, OR if it's a vowel when it shouldn't be, OR if it's empty
                    if is_actual_vowel != expected_vowel or not current_val:
                        if expected_vowel:
                            board[r][c] = random.choices(list(VOWELS), weights=v_weights, k=1)[0]
                        else:
                            board[r][c] = random.choices(list(CONSONANTS), weights=c_weights, k=1)[0]
                        repaired += 1

        if repaired > 0:
            print(f"[BoardGen] Checkerboard Safeguard: Forced {repaired} letters to maintain alternation pattern.")
        return repaired

    def _is_checkerboard_layout(self, board, depth=1):
        """Check if board strictly follows a C/V or V/C alternating pattern."""
        if not board:
            return False
        is_3d = depth > 1 or (isinstance(board, list) and len(board) > 0 and isinstance(board[0], list) and len(board[0]) > 0 and isinstance(board[0][0], list))
        if is_3d:
            return False
        rows = len(board)
        cols = len(board[0]) if rows > 0 and isinstance(board[0], list) else 0
        if rows < 2 or cols < 2:
            return False
        
        p1 = True  # (r+c)%2 != 0 is vowel, == 0 is consonant
        p2 = True  # (r+c)%2 == 0 is vowel, != 0 is consonant
        for r in range(rows):
            for c in range(cols):
                cell = str(board[r][c]).split('/')[0]
                if not cell or not cell.isalpha():
                    return False
                is_v = self._is_vowel(cell)
                if (r + c) % 2 != 0:
                    if not is_v: p1 = False
                    if is_v: p2 = False
                else:
                    if is_v: p1 = False
                    if not is_v: p2 = False
        return p1 or p2

    def _break_accidental_checkerboard(self, board, depth=1, protected_positions=None):
        """If a non-checkerboard board accidentally has strict alternating C/V, break the alternation."""
        if not self._is_checkerboard_layout(board, depth=depth):
            return False
        rows = len(board)
        cols = len(board[0])
        protected = set(protected_positions) if protected_positions else set()
        for r in range(rows):
            for c in range(cols):
                if (r, c) not in protected and "/" not in str(board[r][c]):
                    curr = board[r][c]
                    if not self._is_vowel(curr):
                        board[r][c] = 'E'
                        print(f"[BoardGen] Broke accidental checkerboard pattern at ({r}, {c}) for non-checkerboard board.")
                        return True
        return False
        cols = len(board[0])
        protected = set(protected_positions) if protected_positions else set()
        for r in range(rows):
            for c in range(cols):
                if (r, c) not in protected and "/" not in str(board[r][c]):
                    curr = board[r][c]
                    if not self._is_vowel(curr):
                        board[r][c] = 'E'
                        print(f"[BoardGen] Broke accidental checkerboard pattern at ({r}, {c}) for non-checkerboard board.")
                        return

    def _count_char_on_board(self, board, char, depth=1):
        """Count instances of a specific character (or substring like 'QU') on the board."""
        count = 0
        rows = len(board) if depth == 1 else len(board[0])
        cols = len(board[0]) if depth == 1 else len(board[0][0])
        for f in range(depth):
            for r in range(rows):
                for c in range(cols):
                    cell = board[f][r][c] if depth > 1 else board[r][c]
                    if char in str(cell):
                        count += 1
        return count

    def _is_abundance_limited(self, board, char, board_format="Normal", depth=1):
        """Helper to ensure letters do not exceed abundance limits during sweeps/optimization."""
        # Active Mania letter has no limit
        safe_format = str(board_format or "Normal").strip().upper()
        if "MANIA" in safe_format:
            parts = safe_format.split()
            if len(parts) >= 2 and len(parts[0]) == 1 and parts[0].isalpha():
                if char.upper() == parts[0]:
                    return False

        # Calculate total cells
        rows = len(board) if depth == 1 else len(board[0])
        cols = len(board[0]) if depth == 1 else len(board[0][0])
        total_cells = rows * cols * depth

        # Letter type limits
        VOWELS = {"A", "E", "I", "O", "U"}
        COMMON_CONSONANTS = {"S", "T", "R", "N", "L", "D"}

        upper_char = char.upper()
        if upper_char in VOWELS:
            limit = max(4, int(total_cells * 0.18))
        elif upper_char in COMMON_CONSONANTS:
            limit = max(3, int(total_cells * 0.12))
        else:
            limit = max(2, int(total_cells * 0.09))

        current_count = self._count_char_on_board(board, upper_char, depth)
        return current_count >= limit

    def _is_rare_limited(self, board, char, depth=1):
        """Helper for optimization loops to respect global rare limits (Max 1 per, Max 3 total)."""
        active_mania = getattr(self, 'active_mania_letter', None)
        if active_mania and char == active_mania:
            return False

        rare_letters = {"Q", "Z", "J", "X", "K"}
        if char not in rare_letters:
            return False
            
        # 1. Per-letter limit (Max 1)
        if self._count_char_on_board(board, char, depth) >= 1:
            return True
            
        # 2. Total Cap limit (Max 3 TOTAL across all rares)
        total_rares = 0
        for rl in rare_letters:
            if active_mania and rl == active_mania:
                continue
            total_rares += self._count_char_on_board(board, rl, depth)
        if total_rares >= 3:
            return True
            
        return False

    def _is_vowel(self, char):
        """Helper to check if a letter (or tile string) is a vowel"""
        if not char:
            return False
        # Handle Either/Or L/T - return True if either is a vowel
        letters = str(char).upper().split("/")
        for l in letters:
            if l in VOWELS:
                return True
        return False



    def _is_consonant(self, char):
        """Helper to check if a letter is a consonant"""
        if not char:
            return False
        letters = str(char).upper().split("/")
        for l in letters:
            if l in CONSONANTS:
                return True
        return False

    def _is_alternating_word(self, word_chars):
        """Check if a series of letters strictly alternates C/V"""
        if not word_chars:
            return True
        current_v = self._is_vowel(word_chars[0])
        for i in range(1, len(word_chars)):
            next_v = self._is_vowel(word_chars[i])
            if next_v == current_v:
                return False
            current_v = next_v
        return True

    def _solve_cube_board(self, board, dictionary, min_word_length=3):
        """Find words on a 3x3x3 cube surface using Optimized Backtracking DFS"""
        found = {}  # {word: path}
        import time

        start_t = time.time()
        solver_timeout = 3.0  # Strict 3s timeout for 3D solving
        max_len = 10  # PERFORMANCE: Reset to 10 with neighbor-cache it should be fine.
        visited_cells = set()

        # Pre-calculate neighbors for this solve session (Fast local access)
        # 3x3x3 surface is only 54 cells.
        cube_neighbors = {}
        for fi in range(6):
            for ri in range(3):
                for ci in range(3):
                    cube_neighbors[(fi, ri, ci)] = self._get_cube_neighbors(fi, ri, ci)

        path_list = []


        # REFACTORED DFS for maximum speed: Direct Trie Traversal
        def solve_dfs(f, r, c, node, word_str):
            if time.time() - start_t > solver_timeout:
                return

            char = board[f][r][c]
            # Support Either/Or tiles in 3D (e.g. 'A/B')
            letters = char.split('/') if '/' in char else [char]
            
            for l in letters:
                if l not in node.children:
                    continue
                
                next_node = node.children[l]
                current_word = word_str + l
                
                # Special 'Q' handling (matches QU)
                if l == 'Q' and 'U' in next_node.children:
                    # In 3D, 'Q' is treated as 'QU' for points but only 1 tile
                    next_node = next_node.children['U']
                    current_word += 'U'
                
                if len(current_word) >= min_word_length and next_node.is_word:
                    if current_word not in found:
                        found[current_word] = list(path_list) + [(f, r, c)]
                
                if len(current_word) < max_len:
                    visited_cells.add((f, r, c))
                    path_list.append((f, r, c))
                    for nf, nr, nc in cube_neighbors[(f, r, c)]:
                        if (nf, nr, nc) not in visited_cells:
                            solve_dfs(nf, nr, nc, next_node, current_word)
                    path_list.pop()
                    visited_cells.remove((f, r, c))

        depth_val = len(board)
        rows, cols = len(board[0]), len(board[0][0])
        
        # Determine the correct starting Trie
        from word_validator import word_validator
        d_upper = str(dictionary).upper()
        if d_upper in ["UNIQUECSW", "CSW"]:
            word_validator.ensure_csw_loaded()
            
        if dictionary == 'UniqueNWL':
            start_trie = word_validator.unique_nwl_trie
        elif dictionary == 'UniqueCSW':
            start_trie = word_validator.unique_csw_trie
        elif dictionary == 'CSW':
            start_trie = word_validator.csw_trie
        else:
            start_trie = word_validator.nwl_trie

        for f in range(depth_val):
            for r in range(rows):
                for c in range(cols):
                    if time.time() - start_t > solver_timeout:
                        break
                    solve_dfs(f, r, c, start_trie, "")


        duration = time.time() - start_t
        print(f"[BoardGen] Cube Solver finished in {duration:.2f}s (Words found: {len(found)})")
        return found

    def _embed_bonus_word_cube(self, board, bonus_word, is_checkerboard=False):
        """Backtracking embed on cube surface"""
        p_word = []
        i = 0
        while i < len(bonus_word):
            if i < len(bonus_word) - 1 and bonus_word[i : i + 2].upper() == "QU":
                p_word.append("Q")
                i += 2
            else:
                p_word.append(bonus_word[i].upper())
                i += 1

        depth_val = len(board)
        rows, cols = len(board[0]), len(board[0][0])
        cells = [(f, r, c) for f in range(depth_val) for r in range(rows) for c in range(cols)]
        random.shuffle(cells)

        def backtrack(path):
            if len(path) == len(p_word):
                return path
            cf, cr, cc = path[-1]
            neighbors = self._get_cube_neighbors(cf, cr, cc)
            random.shuffle(neighbors)
            for nf, nr, nc in neighbors:
                if (nf, nr, nc) not in path:
                    if is_checkerboard:
                        # (f+r+c)%2 == 0 is Consonant, == 1 is Vowel
                        expected_vowel = (nf + nr + nc) % 2 != 0
                        if self._is_vowel(p_word[len(path)]) != expected_vowel:
                            continue
                    res = backtrack(path + [(nf, nr, nc)])
                    if res:
                        return res
            return None

        for sf, sr, sc in cells:
            if is_checkerboard:
                expected_vowel = (sf + sr + sc) % 2 != 0
                if self._is_vowel(p_word[0]) != expected_vowel:
                    continue
            path = backtrack([(sf, sr, sc)])
            if path:
                for idx, (f, r, c) in enumerate(path):
                    board[f][r][c] = p_word[idx]
                return path
        return None


def solve_board(board, dictionary="NWL", min_word_length=3):
    """Standalone wrapper for external solving (e.g. history recovery)"""
    from board_generator import BoardGenerator

    bg = BoardGenerator()
    # Support 3x3x3 detect for depth
    is_3d = len(board) > 0 and isinstance(board[0], list) and isinstance(board[0][0], list)
    max_d = 25 if not is_3d else 54
    results = bg._solve_board(
        board, dictionary, min_word_length=min_word_length, max_depth=max_d, store_paths=False
    )
    return list(results.keys()) if results else []


def revalidate_pregenerated_boards(only_aw=False):
    """
    Cycle through all rows in pregenerated_boards, re-solve each board against the
    current dictionaries, and verify its Spinner Set parameters still hold.
    Any board that no longer satisfies its Spinner Set is deleted from pregenerated_boards.
    """
    removed = 0
    checked = 0
    updated = 0
    try:
        import word_validator as wv_mod
        wv = getattr(wv_mod, 'word_validator', None)
        if wv and hasattr(wv, 'ensure_csw_loaded'):
            wv.ensure_csw_loaded()

        bg = BoardGenerator()
        conn = get_db_connection(timeout=60.0, row_factory=sqlite3.Row)
        cursor = conn.cursor()
        rows = cursor.execute("SELECT id, param_key, board_json FROM pregenerated_boards ORDER BY id ASC;").fetchall()

        for row in rows:
            row_id = row['id']
            try:
                params = json.loads(row['param_key'])
                data = json.loads(row['board_json'])
            except Exception:
                cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row_id,))
                removed += 1
                continue

            board_is_aw = bool(params.get('use_added_words', False))
            if only_aw and not board_is_aw:
                continue

            checked += 1
            board = data.get('board')
            if not board:
                cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row_id,))
                removed += 1
                continue

            board_norm_dict = str(params.get('dictionary', 'NWL')).upper().replace('+ AW', '').replace('+AW', '').strip()
            if board_norm_dict not in ('NWL', 'CSW'):
                board_norm_dict = 'NWL'
            min_l_int = int(params.get('min_word_length', 3) or 3)
            word_count_range = params.get('word_count_range')
            norm_diff = _normalize_difficulty_base(params.get('difficulty')) if params.get('difficulty') else None
            board_format_ret = data.get('board_format_ret', data.get('board_format', params.get('board_format', 'Normal')))
            dimensions = str(params.get('dimensions') or params.get('board_dimensions') or '4x4').lower()

            dims_p = dimensions.split('x')
            d_cnt = int(dims_p[0]) if len(dims_p) == 3 else 1
            r_cnt = int(dims_p[1] if len(dims_p) == 3 else dims_p[0]) if len(dims_p) >= 2 else 4
            c_cnt = int(dims_p[2] if len(dims_p) == 3 else dims_p[1]) if len(dims_p) >= 2 else 4
            is_3d = (d_cnt > 1)
            max_d = 54 if is_3d else 25

            solve_dict = f"{board_norm_dict} + AW" if board_is_aw else board_norm_dict
            solved = bg._solve_board(board, solve_dict, min_word_length=min_l_int, max_depth=max_d, store_paths=True) or {}
            playable_words = [w for w in solved.keys() if len(w) >= min_l_int]

            invalid = False
            if not cached_mania_board_is_valid(board, board_format_ret):
                invalid = True

            if not invalid and board_norm_dict == 'CSW' and wv:
                if sum(1 for w in playable_words if wv.is_csw_only(w)) == 0:
                    invalid = True

            if not invalid and board_is_aw and wv:
                if sum(1 for w in playable_words if wv.is_added_word(w)) == 0:
                    invalid = True

            actual_count = len(playable_words)
            if not invalid and board_is_aw and actual_count < 300:
                invalid = True

            if not invalid and word_count_range and not is_board_count_valid(actual_count, word_count_range):
                invalid = True

            if not invalid and sum(1 for w in playable_words if len(w) == min_l_int) < 1:
                invalid = True

            ratio = bg.get_uniqueness_ratio(board, playable_words, rows=r_cnt, cols=c_cnt, dictionary=board_norm_dict, depth=d_cnt)
            if not invalid and norm_diff:
                achieved_diff = bg.get_difficulty_label(ratio, r_cnt, c_cnt, board_norm_dict, depth=d_cnt, min_word_length=min_l_int)
                if _normalize_difficulty_base(achieved_diff) != norm_diff:
                    invalid = True

            if invalid:
                cursor.execute("DELETE FROM pregenerated_boards WHERE id = ?;", (row_id,))
                removed += 1
            else:
                # Keep board_json synchronized with the updated solved words and ratio
                old_words = set(data.get('all_words', []))
                if set(playable_words) != old_words or abs(float(data.get('ratio', 0.0)) - float(ratio)) > 1e-6:
                    data['all_words'] = playable_words
                    data['all_words_dict'] = {w: [list(coord) for coord in path] for w, path in solved.items() if len(w) >= min_l_int}
                    data['ratio'] = ratio
                    cursor.execute("UPDATE pregenerated_boards SET board_json = ? WHERE id = ?;", (json.dumps(data), row_id))
                    updated += 1

        conn.commit()
        conn.close()
        print(f"[BoardGen] Revalidated {checked} pregenerated boards (only_aw={only_aw}): removed={removed}, updated={updated}")
    except Exception as e:
        print(f"[BoardGen] Error revalidating pregenerated boards: {e}")
    return {'checked': checked, 'removed': removed, 'updated': updated}


def revalidate_pregenerated_boards_bg(only_aw=False):
    """Run revalidate_pregenerated_boards in a background daemon thread."""
    t = threading.Thread(target=revalidate_pregenerated_boards, args=(only_aw,), daemon=True)
    t.start()
    return t


if __name__ == "__main__":
    gen = BoardGenerator()
    board, words, bonus_cell = gen.generate_board("4x4", "BACKWARD", (50, 150), "NWL", "Normal", 3, "Normal")
    if board:
        print("Board generated!")
        for row in board:
            print(" ".join(row))
        print(f"\\nFound {len(words)} words")
        print(f"Bonus word: BACKWARD")
    else:
        print("Failed to generate board")
