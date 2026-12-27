# ==============================================================================
# ARCHITECTURAL MANDATE (PREFACE):
# Any fix or rule applied to Game Room boards, Spinner Set configurations,
# word acceptance, or Remaining/All Words tabs MUST be applied identically across:
#   1. Game Rooms (game_room.py / spinner_set.py / board_generator.py)
#   2. Solo & With Friends (private_match_logic.py / app.py)
#   3. Tournaments (tournament_logic.py)
# (Do NOT apply board-grid rules to Multiplayer Subanagrams.)
# The method for generating boards must be unified and identical everywhere.
# ==============================================================================
import sqlite3
import json
import time
import random
from typing import List, Dict
from scoring import calculate_word_score, recompute_global_user_rating
from rating_logic import calculate_proportional_rating_change
from db import get_db, get_db_connection, DB_PATH

# Module-level cache for human stats by rating bracket
# Refreshed dynamically to reflect real human player abilities over time.
_human_stats_cache = {
    'timestamp': 0.0,
    'stats': {}
}

class PrivateMatchManager:
    def __init__(self, db_path=None):
        if db_path is None:
            self.db_path = DB_PATH
        else:
            self.db_path = db_path
        self._last_cleanup = 0.0
        self._init_db()

    def _init_db(self):
        try:
            with get_db(self.db_path) as conn:
                conn.executescript('''
                    CREATE TABLE IF NOT EXISTS private_matches (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        creator_id INTEGER NOT NULL,
                        match_type TEXT NOT NULL, -- 'solo', 'with_friends'
                        parameters TEXT NOT NULL, -- JSON
                        status TEXT DEFAULT 'active', -- 'active', 'completed', 'expired'
                        created_at REAL,
                        last_activity REAL,
                        current_round INTEGER DEFAULT 0,
                        FOREIGN KEY(creator_id) REFERENCES users(id)
                    );

                    CREATE TABLE IF NOT EXISTS private_match_players (
                        match_id INTEGER,
                        user_id INTEGER,
                        username TEXT, -- Cache for AI bots or invited users
                        is_ai INTEGER DEFAULT 0,
                        ai_rating INTEGER,
                        status TEXT DEFAULT 'accepted', -- 'invited', 'accepted', 'declined'
                        PRIMARY KEY(match_id, user_id),
                        FOREIGN KEY(match_id) REFERENCES private_matches(id)
                    );

                    CREATE TABLE IF NOT EXISTS private_match_rounds (
                        match_id INTEGER,
                        round_number INTEGER,
                        board_data TEXT, -- JSON
                        bonus_word TEXT,
                        bonus_cell TEXT, -- NEW: (r, c) or (f, r, c)
                        word_count_range TEXT, -- NEW: Specifically selected range
                        all_words TEXT, -- JSON of all valid words on board
                        start_time REAL,
                        end_time REAL,
                        PRIMARY KEY(match_id, round_number)
                    );

                    CREATE TABLE IF NOT EXISTS private_match_turns (
                        match_id INTEGER,
                        round_number INTEGER,
                        user_id INTEGER,
                        score INTEGER DEFAULT 0,
                        submitted_words TEXT, -- JSON list of objects {word, points, timestamp}
                        submitted_at REAL,
                        PRIMARY KEY(match_id, round_number, user_id)
                    );
                    
                    CREATE TABLE IF NOT EXISTS match_invites (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id INTEGER,
                        sender_id INTEGER,
                        recipient_username TEXT,
                        status TEXT DEFAULT 'pending',
                        created_at REAL
                    );

                    CREATE TABLE IF NOT EXISTS private_match_starts (
                        match_id INTEGER,
                        round_number INTEGER,
                        user_id INTEGER,
                        start_time REAL,
                        PRIMARY KEY(match_id, round_number, user_id)
                    );

                    CREATE TABLE IF NOT EXISTS active_boards (
                        room_id TEXT PRIMARY KEY,
                        board_data TEXT, -- JSON
                        all_words TEXT, -- JSON
                        dictionary TEXT,
                        min_length INTEGER,
                        updated_at REAL,
                        bonus_word TEXT,
                        bonus_cell_json TEXT,
                        board_format TEXT,
                        uniqueness REAL,
                        word_count_range TEXT,
                        active_players_json TEXT
                    );
                ''')
                
                # MIGRATION: Add word_count_range column if it doesn't exist
                try:
                    conn.execute('ALTER TABLE private_match_rounds ADD COLUMN word_count_range TEXT')
                except sqlite3.OperationalError:
                    pass # Column likely already exists
                    
                try:
                    conn.execute('ALTER TABLE private_match_rounds ADD COLUMN bonus_cell TEXT')
                except sqlite3.OperationalError:
                    pass # Column likely already exists

                try:
                    conn.execute('ALTER TABLE private_match_rounds ADD COLUMN board_format TEXT')
                except sqlite3.OperationalError:
                    pass # Column likely already exists
                    
                try:
                    conn.execute('ALTER TABLE private_match_rounds ADD COLUMN dictionary TEXT')
                except sqlite3.OperationalError:
                    pass # Column likely already exists

                try:
                    conn.execute('ALTER TABLE private_match_rounds ADD COLUMN difficulty TEXT')
                except sqlite3.OperationalError:
                    pass # Column likely already exists
        except Exception as e:
            print(f"[PrivateMatchManager] Init DB warning: {e}")

    def get_db(self):
        return get_db_connection(self.db_path, timeout=60.0, row_factory=sqlite3.Row)

    def cleanup_old_data(self, force=False):
        """Delete matches and invites older than 7 days (throttled to once per 6 hours)"""
        now = time.time()
        if not force and (now - self._last_cleanup < 21600):
            return
            
        self._last_cleanup = now
        try:
            with get_db(self.db_path) as conn:
                seven_days_ago = now - (7 * 24 * 60 * 60)
                
                # 1. Get IDs of matches older than 7 days (based on created_at and last_activity)
                old_matches = conn.execute("SELECT id FROM private_matches WHERE created_at < ? OR (last_activity IS NOT NULL AND last_activity < ?)", 
                                           (seven_days_ago, seven_days_ago)).fetchall()
                match_ids = [m[0] for m in old_matches]
                
                if match_ids:
                    placeholders = ','.join(['?'] * len(match_ids))
                    conn.execute(f"DELETE FROM private_match_players WHERE match_id IN ({placeholders})", match_ids)
                    conn.execute(f"DELETE FROM private_match_rounds WHERE match_id IN ({placeholders})", match_ids)
                    conn.execute(f"DELETE FROM private_match_turns WHERE match_id IN ({placeholders})", match_ids)
                    conn.execute(f"DELETE FROM match_invites WHERE match_id IN ({placeholders})", match_ids)
                    conn.execute(f"DELETE FROM private_match_starts WHERE match_id IN ({placeholders})", match_ids)
                    conn.execute(f"DELETE FROM private_matches WHERE id IN ({placeholders})", match_ids)
                    
                # 2. Cleanup stale standalone invites
                conn.execute("DELETE FROM match_invites WHERE created_at < ?", (seven_days_ago,))
        except Exception as e:
            print(f"[PrivateMatchManager] Cleanup Warning: {e}")

    def create_match(self, creator_id, match_type, parameters, participants=None):
        """
        participants: list of {'user_id': id, 'username': name, 'is_ai': bool, 'ai_rating': optional}
        """
        # Parse dictionary name and extract use_added_words if needed
        dict_name = parameters.get('dictionary', 'NWL')
        use_aw_flag = False
        if dict_name == 'random':
            # Spin will happen per round
            pass
        elif dict_name:
            if '+ AW' in str(dict_name) or '+AW' in str(dict_name):
                use_aw_flag = True
                dict_name = str(dict_name).replace('+ AW', '').replace('+AW', '').strip()
                parameters['dictionary'] = dict_name
                parameters['use_added_words'] = True
            elif dict_name == 'AW':
                use_aw_flag = True
                dict_name = 'NWL'
                parameters['dictionary'] = dict_name
                parameters['use_added_words'] = True
            else:
                parameters['use_added_words'] = False

        conn = self.get_db()
        now = time.time()
        
        # 1. Verify all non-AI participants exist (case-insensitively) and check invite settings
        if participants:
            disabled_invite_users = []
            for p in participants:
                if not p.get('is_ai'):
                    user = conn.execute('SELECT id, username FROM users WHERE username = ? COLLATE NOCASE', (p['username'],)).fetchone()
                    if not user:
                        conn.close()
                        raise ValueError(f"User '{p['username']}' does not exist.")
                    # Use canonical username to ensure correct casing in invites/player records
                    p['username'] = user[1]

                    # Check if user has match/room invitations toggled off
                    inv_setting = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'allow_invites'", (user[0],)).fetchone()
                    if inv_setting:
                        val = str(inv_setting[0]).lower()
                        if val in ('false', '0', 'off'):
                            disabled_invite_users.append(user[1])

            if disabled_invite_users:
                conn.close()
                if len(disabled_invite_users) == 1:
                    raise ValueError(f"User '{disabled_invite_users[0]}' has invites toggled off.")
                else:
                    raise ValueError(f"The following users have invites toggled off: {', '.join(disabled_invite_users)}")
        
        # 2. Create Match Entry (Start at round 0 so it's not active until board is ready)
        cur = conn.execute('''
            INSERT INTO private_matches (creator_id, match_type, parameters, created_at, last_activity, current_round)
            VALUES (?, ?, ?, ?, ?, 0)
        ''', (creator_id, match_type, json.dumps(parameters), now, now))
        match_id = cur.lastrowid
        
        # 3. Add Participants
        # Creator is always in
        conn.execute('''
            INSERT INTO private_match_players (match_id, user_id, username, status)
            VALUES (?, ?, (SELECT username FROM users WHERE id=?), 'accepted')
        ''', (match_id, creator_id, creator_id))
        
        if participants:
            for p in participants:
                # If they are AI, add them directly
                if p.get('is_ai'):
                    conn.execute('''
                        INSERT INTO private_match_players (match_id, user_id, username, is_ai, ai_rating, status)
                        VALUES (?, ?, ?, 1, ?, 'accepted')
                    ''', (match_id, -random.randint(1000, 999999), p['username'], p.get('ai_rating', 1200)))
                else:
                    # If they are invited users
                    # We create an invitation. They only become 'accepted' when they click it.
                    conn.execute('''
                        INSERT INTO match_invites (match_id, sender_id, recipient_username, created_at)
                        VALUES (?, ?, ?, ?)
                    ''', (match_id, creator_id, p['username'], now))

        conn.commit()
        conn.close()
        
        # 4. Spawn background thread to generate board and activate match
        import threading
        thread = threading.Thread(
            target=self._async_generate_round,
            args=(match_id, parameters),
            daemon=True
        )
        thread.start()
        
        return match_id

    def _async_generate_round(self, match_id, parameters):
        try:
            print(f"[AsyncBoardGen] Starting background board generation for match {match_id}...")
            conn = self.get_db()
            self.generate_round(match_id, 1, parameters, conn=conn)
            conn.execute('UPDATE private_matches SET current_round = 1 WHERE id = ?', (match_id,))
            conn.commit()
            conn.close()
            print(f"[AsyncBoardGen] Successfully activated match {match_id} with round 1.")
        except Exception as e:
            print(f"[AsyncBoardGen] ERROR generating board for match {match_id}: {e}")

    def generate_round(self, match_id, round_number, parameters, conn=None):
        from board_generator import BoardGenerator
        from word_validator import word_validator
        
        # USE UNIQUE SEEDING TO PREVENT BOARD REUSE ACROSS PROCESSES
        import random
        random.seed()

        bg = BoardGenerator()
        bonus_cell = None # Initialize to avoid NameError
        dims = parameters.get('board_dimensions', '4x4')
        dict_name = parameters.get('dictionary', 'NWL')
        try:
            min_len = int(parameters.get('min_word_length', 3) or 3)
        except Exception:
            min_len = 3

        # Bonus word selection BEFORE board generation to allow embedding
        # Guarantee bonus_word_length >= min_len
        valid_bonus_lens = [l for l in [6, 7, 8, 9, 10] if l >= min_len]
        if not valid_bonus_lens:
            valid_bonus_lens = [max(6, min_len)]
        bonus_len_choice = parameters.get('bonus_word_length', 'random')
        if bonus_len_choice == 'random' or not bonus_len_choice or str(bonus_len_choice) == '0':
             import random
             bonus_len = random.choice(valid_bonus_lens)
        else:
             try:
                 bonus_len = max(min_len, int(bonus_len_choice))
             except:
                 import random
                 bonus_len = random.choice(valid_bonus_lens)
        bonus_word = ""
        # Check if the format allows a bonus word
        target_format = parameters.get('board_format', 'Normal')
        from spinner_set import SpinnerSet
        if target_format == 'random':
            target_format = SpinnerSet._spin_board_format(is_24h=False, dimensions=dims)
            
        if '3x3x3' in str(dims) and 'bounce' in target_format.lower():
            target_format = 'Normal'
        
        # 0. Handle "Mania" without a prefix (ensure 33% vowels, 67% consonants)
        if target_format.strip() == 'Mania':
            import random
            if random.random() < 0.33:
                mania_letter = random.choice('AEIOU')
            else:
                mania_letter = random.choice('BCDFGHJKLMNPQRSTVWXYZ')
            target_format = f"{mania_letter} Mania"
            
        target_difficulty = parameters.get('difficulty', 'random')
        if target_difficulty == 'random':
            target_difficulty = SpinnerSet._spin_difficulty(dims, min_len)
        else:
            target_difficulty = SpinnerSet.format_difficulty_with_pct(target_difficulty)
            
        # Randomize dictionary for each round if it's not fixed
        use_aw_flag = bool(parameters.get('use_added_words', False))
        if dict_name == 'random':
            dict_name = SpinnerSet._spin_dictionary()
            use_aw_flag = False

        # Extract + AW from dictionary name (preserving existing use_added_words flag)
        if dict_name and ('+ AW' in str(dict_name) or '+AW' in str(dict_name)):
            use_aw_flag = True
            dict_name = str(dict_name).replace('+ AW', '').replace('+AW', '').strip()
        elif dict_name == 'AW':
            use_aw_flag = True
            dict_name = 'NWL'
            
        parameters['dictionary'] = dict_name
        parameters['use_added_words'] = use_aw_flag
        display_dict_name = f"{dict_name} + AW" if use_aw_flag else dict_name

        is_24h_match = int(parameters.get('time_limit', 60) or 60) >= 86400
        target_range = parameters.get('word_count_range', 'random')
        if is_24h_match:
            target_range = '300-400'
        elif target_range == 'random':
            target_range = SpinnerSet._spin_word_count(dict_name, min_len, target_difficulty, dims, use_added_words=use_aw_flag)
        else:
            if use_aw_flag and target_range in ['50-100', '100-200', '200-300']:
                target_range = '300-400'
            elif not use_aw_flag and target_range == '400-500':
                target_range = '300-400'
        
        fmt_check = target_format.lower()
        if bonus_len > 0:
            from word_validator import word_validator
            if dict_name == 'CSW':
                word_validator.ensure_csw_loaded()
                dictionary_set = word_validator.csw_words
            else:
                dictionary_set = word_validator.nwl_words
            base_diff = SpinnerSet.strip_difficulty_pct(target_difficulty)
            potential_dict_words = [
                w for w in dictionary_set
                if len(w) == bonus_len and (base_diff not in ['Medium', 'Hard'] or 'ING' not in w.upper())
            ]
            if potential_dict_words:
                bonus_word = random.choice(potential_dict_words)
        
        # Generate board (always pass use_added_words=use_aw_flag)
        res = bg.generate_board(
            dimensions=dims,
            bonus_word=bonus_word,
            word_count_range=target_range,
            dictionary=dict_name,
            board_format=target_format,
            min_word_length=min_len,
            difficulty=target_difficulty,
            use_added_words=use_aw_flag
        )
        board, all_words_on_board, bonus_cell, updated_format, all_words_dict = res[0], res[1], res[2], res[3], res[4]
        u_ratio = res[5] if len(res) >= 6 else None
        if len(res) >= 7 and res[6]:
            bonus_word = res[6]
        # Use the updated format (e.g. "X Mania" instead of just "Mania")
        target_format = updated_format
        target_difficulty = SpinnerSet.format_difficulty_with_pct(target_difficulty, u_ratio)
        
        # Strict Format Lockdown: bonus_cell is ONLY allowed for Bonus Letter format (NEVER Either/Or or Normal)
        f_low = str(target_format).lower().strip()
        if not ('bonus letter' in f_low or f_low == 'bonus'):
             bonus_cell = None
        
        # Fact check word count range & min word length
        all_words_on_board = [w for w in (all_words_on_board or []) if len(w) >= min_len]
        if all_words_on_board:
            actual_min = min(len(w) for w in all_words_on_board)
            if actual_min > min_len:
                min_len = actual_min
        if isinstance(all_words_dict, dict):
            all_words_dict = {w: p for w, p in all_words_dict.items() if len(w) >= min_len}
        actual_wc = len(all_words_dict or all_words_on_board or [])
        factual_range = SpinnerSet.get_factchecked_wc_range(actual_wc, use_added_words=use_aw_flag, dictionary=dict_name)

        now = time.time()
        # Round-start time is when board is generated, but turn-timers start on client when they click Play.
        # We set end_time to 0 to signal it hasn't started its timed phase yet.
        end_time = 0
        
        external_conn = conn is not None
        if not external_conn:
            conn = self.get_db()

        try:
            conn.execute('''
                INSERT INTO private_match_rounds (match_id, round_number, board_data, bonus_word, bonus_cell, word_count_range, all_words, start_time, end_time, board_format, dictionary, difficulty)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (match_id, round_number, json.dumps(board), bonus_word, json.dumps(bonus_cell) if bonus_cell else None, json.dumps(factual_range), json.dumps(all_words_dict), now, end_time, target_format, display_dict_name, target_difficulty))
        except Exception as e:
            print(f"FAILED TO INSERT ROUND: {e}")
            print(f"DEBUG LOCALS: board={ 'board' in locals() }, bonus_cell={ 'bonus_cell' in locals() }, target_format={ 'target_format' in locals() }")
            raise e
        
        if not external_conn:
            conn.commit()
            conn.close()

    def get_matches_for_user(self, user_id, username):
        """
        Returns { 'your_turn': [], 'their_turn': [], 'history': [] }
        """
        self.cleanup_old_data()
        
        conn = self.get_db()
        conn.row_factory = sqlite3.Row
        
        # Matches where user is a participant
        all_p_matches = conn.execute('''
            SELECT m.*, mp.status as my_status
            FROM private_matches m
            JOIN private_match_players mp ON m.id = mp.match_id
            WHERE mp.user_id = ? AND m.status != 'expired' AND m.match_type != 'solo'
        ''', (user_id,)).fetchall()
        
        results = {'your_turn': [], 'their_turn': [], 'history': []}
        
        now = time.time()
        
        for m in all_p_matches:
            match_id = m['id']
            curr_round = m['current_round']
            
            # Allow matches that are still initializing (round 0) to show up in lists
            pass
            
            # Check if user has submitted for this round
            turn = conn.execute('''
                SELECT 1 FROM private_match_turns 
                WHERE match_id = ? AND round_number = ? AND user_id = ?
            ''', (match_id, curr_round, user_id)).fetchone()
            
            # Check round timing and get round-specific parameters
            round_info = conn.execute('''
                SELECT end_time, word_count_range, dictionary, difficulty, board_format, bonus_word FROM private_match_rounds 
                WHERE match_id = ? AND round_number = ?
            ''', (match_id, curr_round)).fetchone()
            
            if round_info and round_info['end_time'] > 0 and round_info['end_time'] < now:
                # Expired match
                conn.execute("UPDATE private_matches SET status = 'expired' WHERE id = ?", (match_id,))
                continue

            # Participants (Accepted)
            players = conn.execute('''
                SELECT user_id, username, is_ai, 'accepted' as status FROM private_match_players 
                WHERE match_id = ?
            ''', (match_id,)).fetchall()
            players_list = [dict(p) for p in players]
            
            # Invited (Pending)
            invites = conn.execute('''
                SELECT -1 as user_id, recipient_username as username, 0 as is_ai, 'pending' as status 
                FROM match_invites WHERE match_id = ?
            ''', (match_id,)).fetchall()
            players_list.extend([dict(i) for i in invites])
            
            # Submissions for this round
            submissions = conn.execute('''
                SELECT user_id FROM private_match_turns 
                WHERE match_id = ? AND round_number = ?
            ''', (match_id, curr_round)).fetchall()
            submitted_ids = [s['user_id'] for s in submissions]
            
            # --- FILTER ABANDONED MATCHES ---
            # (Fixing 'With Friends' matches in history with only one player)
            # If no one joined or everyone declined, hide it.
            if len(players_list) <= 1:
                continue

            match_data = dict(m)
            match_data['parameters'] = json.loads(m['parameters'])
            
            # Override with round-specific range if it exists
            if round_info and round_info['word_count_range']:
                try:
                    match_data['parameters']['word_count_range'] = json.loads(round_info['word_count_range'])
                except:
                    pass
            if round_info:
                try:
                    if round_info['dictionary']:
                        match_data['parameters']['dictionary'] = round_info['dictionary']
                    if round_info['difficulty']:
                        match_data['parameters']['difficulty'] = round_info['difficulty']
                    if round_info['board_format']:
                        match_data['parameters']['board_format'] = round_info['board_format']
                    b_word = round_info['bonus_word']
                    if b_word:
                        match_data['parameters']['bonus_word_length'] = len(b_word)
                    else:
                        match_data['parameters']['bonus_word_length'] = 'None'
                except:
                    pass
                    
            match_data['players'] = players_list
            match_data['round_info'] = {'end_time': round_info['end_time']} if round_info else {}
            
            if not turn:
                results['your_turn'].append(match_data)
            else:
                # Check if anyone else (accepted or pending) still has to go
                others_pending = False
                for p in players_list:
                    # Status 'pending' means they haven't joined yet, but we're still waiting on them
                    if p['status'] in ('accepted', 'pending') and not p['is_ai'] and p['user_id'] != user_id and p['user_id'] not in submitted_ids:
                        others_pending = True
                        break
                
                if others_pending:
                    results['their_turn'].append(match_data)
                else:
                    results['history'].append(match_data)
                    
        # Sort history by last activity and limit to 25
        results['history'].sort(key=lambda x: x.get('last_activity', 0), reverse=True)
        results['history'] = results['history'][:25]

        conn.close()
        return results

    def record_start_time(self, match_id, round_number, user_id):
        """Records when a user starts their turn, or returns the existing start time"""
        conn = self.get_db()
        try:
            # Check if turn already exists. If it exists, we strictly CANNOT reset it.
            turn = conn.execute('''
                SELECT 1 FROM private_match_turns 
                WHERE match_id = ? AND round_number = ? AND user_id = ?
            ''', (match_id, round_number, user_id)).fetchone()
            
            row = conn.execute('''
                SELECT start_time FROM private_match_starts 
                WHERE match_id = ? AND round_number = ? AND user_id = ?
            ''', (match_id, round_number, user_id)).fetchone()
            
            now = time.time()
            if row:
                st = row['start_time']
                # STALE CHECK: If it was recorded more than 30 mins ago AND they haven't submitted yet, 
                # we'll allow a reset (this handles cases where the browser crashed or they disconnected).
                if (now - st > 1800) and not turn:
                    conn.execute('''
                        DELETE FROM private_match_starts 
                        WHERE match_id = ? AND round_number = ? AND user_id = ?
                    ''', (match_id, round_number, user_id))
                    # Fall through to record a fresh one below
                else:
                    return st
            
            # Record it now
            conn.execute('''
                INSERT INTO private_match_starts (match_id, round_number, user_id, start_time)
                VALUES (?, ?, ?, ?)
            ''', (match_id, round_number, user_id, now))
            conn.commit()
            return now
        except Exception as e:
            print(f"Error in record_start_time: {e}")
            return time.time()
        finally:
            conn.close()

    def submit_turn(self, match_id, round_number, user_id, words_data, score):
        conn = self.get_db()
        try:
            match_id = int(match_id)
            round_number = int(round_number)
            user_id = int(user_id)
            now = time.time()
            
            # Check if already submitted
            existing = conn.execute('SELECT 1 FROM private_match_turns WHERE match_id=? AND round_number=? AND user_id=?',
                                  (match_id, round_number, user_id)).fetchone()
            if existing:
                # Idempotent success (avoid double-submit error)
                conn.close()
                return

            # Record Turn (Enforce floor of 0)
            score = max(0, int(score))

            conn.execute('''
                INSERT INTO private_match_turns (match_id, round_number, user_id, score, submitted_words, submitted_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (match_id, round_number, user_id, score, json.dumps(words_data), now))
            
            # If all humans have submitted (including invited ones who haven't accepted yet), generate AI turns
            players = conn.execute('SELECT user_id, is_ai, ai_rating FROM private_match_players WHERE match_id = ?', (match_id,)).fetchall()
            invites = conn.execute('SELECT 1 FROM match_invites WHERE match_id = ? AND status = ?', (match_id, 'pending')).fetchall()
            
            submissions = conn.execute('SELECT user_id FROM private_match_turns WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchall()
            submitted_ids = [s['user_id'] for s in submissions]
            
            print(f"DEBUG: Match {match_id} Round {round_number}. Submitted: {submitted_ids}. Players: {[p['user_id'] for p in players]}. Pending Invites: {len(invites)}")

            humans = [p for p in players if not p['is_ai']]
            ais = [p for p in players if p['is_ai']]
            
            # Only consider humans done if all accepted humans have submitted AND no pending invites remain
            all_humans_done = all(h['user_id'] in submitted_ids for h in humans) and len(invites) == 0
            
            if all_humans_done and ais:
                match_data = conn.execute('SELECT parameters FROM private_matches WHERE id = ?', (match_id,)).fetchone()
                duration = 60
                if match_data:
                    params = json.loads(match_data['parameters'])
                    duration = params.get('time_limit', 60)

                round_data = conn.execute('SELECT * FROM private_match_rounds WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchone()
                if round_data:
                    rd = dict(round_data)
                    all_possible_words = json.loads(rd['all_words'])
                    bonus_word = rd['bonus_word']
                    board_format = rd.get('board_format', 'Normal')
                    bonus_cell_str = rd.get('bonus_cell', None)
                    bonus_cell = json.loads(bonus_cell_str) if bonus_cell_str else None
                    
                    for ai in ais:
                        if ai['user_id'] not in submitted_ids:
                            ai_words, ai_score = self.generate_ai_submission(
                                ai['ai_rating'], 
                                all_possible_words, 
                                bonus_word, 
                                board_format=board_format,
                                bonus_cell=bonus_cell,
                                duration=duration
                            )
                            conn.execute('''
                                INSERT INTO private_match_turns (match_id, round_number, user_id, score, submitted_words, submitted_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                            ''', (match_id, round_number, ai['user_id'], ai_score, json.dumps(ai_words), now))

            # --- ROUND ADVANCEMENT ---
            # Re-fetch submissions to include newly generated AI turns
            submissions = conn.execute('SELECT user_id FROM private_match_turns WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchall()
            submitted_ids = [s['user_id'] for s in submissions]
            
            all_done = all(p['user_id'] in submitted_ids for p in players) and len(invites) == 0
            
            if all_done:
                # --- SPLIT POINTS RECALCULATION (Private Match) ---
                match_row = conn.execute('SELECT parameters FROM private_matches WHERE id = ?', (match_id,)).fetchone()
                if match_row:
                    params = json.loads(match_row['parameters'])
                    if params.get('game_type') == 'split':
                        print(f"DEBUG: All players done for Split Points match {match_id}. Recalculating scores...")
                        # 1. Gather ALL submissions for this round
                        turns = conn.execute('SELECT user_id, submitted_words FROM private_match_turns WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchall()
                        user_submissions = {t['user_id']: json.loads(t['submitted_words']) for t in turns}
                        
                        # 2. Count finders for each word
                        word_finders = {} # {WORD: [user_id, ...]}
                        for uid, words in user_submissions.items():
                            for w in words:
                                word_text = w['word'].upper()
                                if word_text not in word_finders:
                                    word_finders[word_text] = []
                                word_finders[word_text].append(uid)
                        
                        # 3. Recalculate each user's score and points
                        for uid, words in user_submissions.items():
                            new_total_score = 0
                            for w in words:
                                word_text = w['word'].upper()
                                finders = word_finders.get(word_text, [])
                                count = len(finders)
                                
                                # Original score was for "only me"
                                original_points = w.get('points', 0)
                                
                                # If it's a negative penalty, everyone gets -3 (NOT split)
                                if original_points < 0:
                                    w['shared_count'] = 1
                                    # No change to pts
                                else:
                                    w['shared_count'] = count
                                    # SPLIT LOGIC: (points + count -1) // count
                                    new_pts = (original_points + count - 1) // count
                                    w['points'] = new_pts
                                    # Update score_details if present
                                    if 'score_details' in w and w['score_details']:
                                        sd = w['score_details']
                                        sd['total'] = new_pts
                                        sd['base'] = (sd.get('base', 0) + count - 1) // count
                                        sd['bonus_word_points'] = (sd.get('bonus_word_points', 0) + count - 1) // count
                                        sd['bonus_letter_points'] = (sd.get('bonus_letter_points', 0) + count - 1) // count

                                new_total_score += w['points']
                                
                            # Enforce floor of 0
                            new_total_score = max(0, new_total_score)
                            
                            # 4. Update the turn in the DB
                            conn.execute('UPDATE private_match_turns SET score = ?, submitted_words = ? WHERE match_id = ? AND round_number = ? AND user_id = ?',
                                         (new_total_score, json.dumps(words), match_id, round_number, uid))
                        
                # Apply Rating Changes
                try:
                    self._apply_match_ratings(match_id, round_number, conn)
                except Exception as re:
                    print(f"Rating Error in Private Match {match_id}: {re}")

                # Mark match as completed instead of advancing round
                # This ensures it moves to History correctly.
                # Rematch can be used to start a fresh match.
                conn.execute("UPDATE private_matches SET status = 'completed', last_activity = ? WHERE id = ?", (now, match_id))
                conn.commit()
            else:
                conn.commit()
        except Exception as e:
            conn.rollback()
            print(f"ERROR in submit_turn: {e}")
            raise e
        finally:
            conn.close()

    def generate_ai_submission(self, rating, possible_words, bonus_word, board_format='Normal', bonus_cell=None, duration=60, game_type=None, board_dimensions=None):
        # AI Logic (Per-Config & Exact-Rating Dynamic Human Performance Model):
        # Segments human round_history by constant parameter configuration (game_type, board_dimensions, duration)
        # and weights nearby ratings around the bot's exact rating (scaling cleanly past 2400, 3700+).
        
        if rating is None: rating = 1200
        r = max(400, min(5000, int(rating)))
        def _norm_gt(gt):
            s = str(gt or 'accumulative').lower().replace('solo_', '')
            return 'accumulative' if s in ('', 'classic') else s

        cfg_key = (
            _norm_gt(game_type),
            str(board_dimensions or '').lower(),
            int(duration or 45)
        )
        
        # Update/load the human stats cache to adjust for rating inflation/deflation
        global _human_stats_cache
        now = time.time()
        # Refresh cache every hour (3600 seconds)
        if now - _human_stats_cache.get('timestamp', 0.0) >= 3600:
            try:
                try:
                    from app import DB_PATH
                except ImportError:
                    DB_PATH = "morpheme.db"
                
                conn = sqlite3.connect(DB_PATH, timeout=10)
                cur = conn.execute('''
                    SELECT user_rating, wpm, words_json, game_type, board_dimensions, round_duration
                    FROM round_history
                    WHERE user_id > 0
                      AND round_duration < 7200
                      AND total_score > 0
                      AND LOWER(COALESCE(game_type, 'accumulative')) IN ('accumulative', 'classic', 'solo_accumulative')
                    ORDER BY timestamp DESC
                    LIMIT 2500
                ''')
                rows = cur.fetchall()
                conn.close()
                
                records = []
                for r_rating, r_wpm, r_wjson, r_gt, r_dims, r_dur in rows:
                    try:
                        words = json.loads(r_wjson)
                        num_words = len(words)
                        if num_words <= 0:
                            continue
                        avg_len = sum(len(w['word']) for w in words) / num_words
                        csw_words = sum(1 for w in words if word_validator.is_csw_only(w['word']))
                        csw_ratio = csw_words / num_words
                    except Exception:
                        continue
                    dur_val = int(r_dur or 45)
                    wpm_val = r_wpm or (num_words * 60.0 / max(1, dur_val))
                    rec_cfg = (
                        _norm_gt(r_gt),
                        str(r_dims or '').lower(),
                        dur_val
                    )
                    records.append((rec_cfg, int(r_rating or 1200), float(wpm_val), float(avg_len), float(csw_ratio)))
                
                _human_stats_cache['records'] = records
                _human_stats_cache['timestamp'] = now
                print(f"[AI-Dynamic] Cached {len(records)} human round records across configs.")
            except Exception as e:
                print(f"[AI-Dynamic] Error updating human stats cache: {e}")

        def _weighted_stats(candidates):
            total_w = 0.0
            sum_wpm = 0.0
            sum_len = 0.0
            sum_csw = 0.0
            for _, rec_r, rec_wpm, rec_len, rec_csw in candidates:
                w = 1.0 / (1.0 + abs(rec_r - r) / 100.0)
                total_w += w
                sum_wpm += w * rec_wpm
                sum_len += w * rec_len
                sum_csw += w * rec_csw
            if total_w <= 0:
                return None
            return {
                'wpm': sum_wpm / total_w,
                'avg_len': sum_len / total_w,
                'csw_ratio': sum_csw / total_w,
                'n': len(candidates)
            }

        records = _human_stats_cache.get('records', [])
        has_cfg = bool(cfg_key[0] and cfg_key[1])
        stats = None
        tier_label = 'curve'

        if records:
            if has_cfg:
                cfg_tight = [rec for rec in records if rec[0] == cfg_key and abs(rec[1] - r) <= 200]
                if len(cfg_tight) >= 5:
                    stats = _weighted_stats(cfg_tight)
                    tier_label = f"cfg±200({len(cfg_tight)})"
                else:
                    cfg_wide = [rec for rec in records if rec[0] == cfg_key and abs(rec[1] - r) <= 400]
                    if len(cfg_wide) >= 5:
                        stats = _weighted_stats(cfg_wide)
                        tier_label = f"cfg±400({len(cfg_wide)})"
            if not stats:
                glob_tight = [rec for rec in records if abs(rec[1] - r) <= 200]
                if len(glob_tight) >= 5:
                    stats = _weighted_stats(glob_tight)
                    tier_label = f"global±200({len(glob_tight)})"

        # Continuous uncapped mathematical curves (scale cleanly from 400 to 2400, 3700+)
        curve_wpm = 3.0 + (r / 190.0) ** 1.32
        curve_len_pen = min(0.98, 0.50 + (r / 6200.0))
        curve_csw_pen = min(1.0, 0.01 + ((r / 3200.0) ** 2.6) * 0.99)

        if stats:
            # Blend empirical config+rating human stats with exact-rating curve so 2400 vs 3700 stay distinct
            emp_wpm = max(4.0, min(80.0, stats['wpm']))
            emp_len_pen = 0.6 + (max(5.0, min(7.2, stats['avg_len'])) - 5.0) * 0.17
            emp_csw_pen = max(0.01, min(1.0, stats['csw_ratio']))
            wpm = max(4.0, min(80.0, 0.75 * emp_wpm + 0.25 * curve_wpm))
            len_penalty = max(0.50, min(0.98, 0.75 * emp_len_pen + 0.25 * curve_len_pen))
            csw_penalty = max(0.01, min(1.0, 0.75 * emp_csw_pen + 0.25 * curve_csw_pen))
            print(f"[AI-Dynamic] Bot rating {r} {cfg_key} [{tier_label}]: WPM={wpm:.2f}, LenPen={len_penalty:.2f}, CSWPen={csw_penalty:.2f}")
        else:
            wpm = max(4.0, min(80.0, curve_wpm))
            len_penalty = curve_len_pen
            csw_penalty = curve_csw_pen
            print(f"[AI-Dynamic] Bot rating {r} {cfg_key} [curve]: WPM={wpm:.2f}, LenPen={len_penalty:.2f}, CSWPen={csw_penalty:.2f}")
        
        # Total words count based on duration
        count = int((duration / 60.0) * wpm)
        
        if not possible_words:
             return [], 0
            
        # Avoid 0
        count = max(1, min(count, len(possible_words)))

        # Sort words to identify high-scorers
        word_scores = []
        is_dict = isinstance(possible_words, dict)
        
        for w in possible_words:
            w_path = possible_words[w] if is_dict else None
            word_scores.append((w, calculate_word_score(
                w, 
                bonus_word, 
                path=w_path,
                board_format=board_format, 
                bonus_cell=bonus_cell, 
                is_private=True
            )))
        
        # Sort by points descending
        word_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Partition words into Hard (top 20%), Medium (next 30%), Easy (bottom 50%)
        num_hard = max(1, int(len(word_scores) * 0.2))
        num_med = max(1, int(len(word_scores) * 0.3))
        
        hard_pool = word_scores[:num_hard]
        med_pool = word_scores[num_hard:num_hard+num_med]
        easy_pool = word_scores[num_hard+num_med:]
        if not easy_pool: easy_pool = word_scores # Fallback if very few words
        
        # Determine human-like find ratios based on AI rating (scales cleanly past 2400, 3700+)
        hard_pct = max(0.0, min(0.55, (r - 1000) / 5000.0))
        med_pct = max(0.10, min(0.45, (r - 600) / 3000.0))
        easy_pct = max(0.0, 1.0 - hard_pct - med_pct)
            
        selected_words = []
        unpicked = list(word_scores)
        
        from word_validator import word_validator
        def get_human_weight(w_str):
            w_u = w_str.upper()
            weight = 100.0
            if len(w_u) > 5: 
                weight *= (len_penalty ** (len(w_u) - 5))
            rare_letters = {'Z': 0.1, 'Q': 0.1, 'X': 0.2, 'J': 0.2, 'K': 0.5, 'V': 0.5}
            for char in w_u:
                if char in rare_letters: weight *= rare_letters[char]
            if hasattr(word_validator, 'is_csw_only') and word_validator.is_csw_only(w_u):
                weight *= csw_penalty
            return max(0.1, weight)
        
        for _ in range(count):
            if not unpicked: break
            roll = random.random()
            
            if roll < hard_pct and hard_pool and any(w in unpicked for w in hard_pool):
                valid = [w for w in hard_pool if w in unpicked]
            elif roll < hard_pct + med_pct and med_pool and any(w in unpicked for w in med_pool):
                valid = [w for w in med_pool if w in unpicked]
            else:
                valid = [w for w in easy_pool if w in unpicked]
                if not valid: valid = unpicked # Fallback if empty
                
            if valid:
                weights = [get_human_weight(x[0]) for x in valid]
                word = random.choices(valid, weights=weights, k=1)[0]
            else:
                word = random.choice(unpicked)
                
            selected_words.append(word)
            unpicked.remove(word)
        
        # Bonus word chance (scales with rating)
        bonus_chance = max(0, min(0.95, (r - 600) / 1800))
        if bonus_word and random.random() < bonus_chance:
            if not any(w[0] == bonus_word for w in selected_words):
                bonus_pts = calculate_word_score(
                    bonus_word, 
                    bonus_word, 
                    board_format=board_format, 
                    bonus_cell=bonus_cell, 
                    is_private=True
                )
                bonus_tuple = (bonus_word, bonus_pts)
                if len(selected_words) > 0:
                    idx = random.randint(0, len(selected_words) - 1)
                    selected_words[idx] = bonus_tuple
                else:
                    selected_words.append(bonus_tuple)
        
        # Construct word objects with randomized points and timestamps
        submission = []
        total_score = 0
        
        # Spread words across the entire round
        # bots start slightly late and finish before round end
        start_offset = 2.0
        effective_duration = max(5.0, duration - 6.0)
        
        # Randomize the order of submission times
        times = [start_offset + (random.random() * effective_duration) for _ in range(len(selected_words))]
        times.sort()
        
        for i, (w, pts) in enumerate(selected_words):
            # Recalculate with details for the submission record
            res = calculate_word_score(
                w, 
                bonus_word, 
                board_format=board_format, 
                bonus_cell=bonus_cell, 
                is_private=True,
                return_details=True
            )
            submission.append({
                'word': w,
                'points': res['total'],
                'is_bonus': (bonus_word and w == bonus_word.upper()),
                'score_details': res,
                'time_offset': times[i]
            })
            total_score += res['total']
            
        total_score = max(0, total_score)
        return submission, total_score

    def _apply_match_ratings(self, match_id, round_number, conn):
        """Calculates and persists rating changes for a completed private match round."""
        m = conn.execute('SELECT creator_id, match_type, parameters FROM private_matches WHERE id = ?', (match_id,)).fetchone()
        if not m: return
        
        params = json.loads(m['parameters'])
        # Config key for user_ratings table
        board_dims = params.get('board_dimensions', '4x4')
        time_limit = params.get('time_limit', 60)
        match_type_raw = m['match_type']
        
        # We use a similar config key to GameRoom for cross-compatibility
        # Format: game_type|dims|time
        config_key = f"{match_type_raw}|{board_dims}|{time_limit}"
        
        is_24h = (int(time_limit) >= 7200)
        if is_24h:
            print(f"[PrivateMatch] 24-hour match: skipping rating updates.")
            return
            
        # Participants and turns
        players_rows = conn.execute('SELECT user_id, username, is_ai, ai_rating FROM private_match_players WHERE match_id = ?', (match_id,)).fetchall()
        turns_rows = conn.execute('SELECT user_id, score, submitted_words FROM private_match_turns WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchall()
        
        turns_map = {t['user_id']: {'score': t['score'], 'words': json.loads(t['submitted_words'] or '[]')} for t in turns_rows}
        
        # Build Player objects for the rating logic
        class MockPlayer:
            def __init__(self, user_id, username, rating, score, words, is_ai):
                self.user_id = user_id
                self.username = username
                self.rating = rating
                self.score = score
                self.submitted_words = words
                self.invalid_words = [] # Private turns only store successful submissions usually
                self.is_ai = is_ai
                self.is_guest = False # Private match participants are never guests
                self.joined_mid_round = False
        
        players = []
        for pr in players_rows:
            uid = pr['user_id']
            turn_data = turns_map.get(uid, {'score': 0, 'words': []})
            score = turn_data['score']
            words = turn_data['words']
            
            rating = 1200
            if pr['is_ai']:
                rating = pr['ai_rating']
            else:
                # First check config-specific, then default to 1200
                r_row = conn.execute('SELECT rating FROM user_ratings WHERE user_id = ? AND config_key = ?', (uid, config_key)).fetchone()
                if r_row:
                    rating = r_row[0]
                else:
                    rating = 1200
            
            players.append(MockPlayer(uid, pr['username'], rating, score, words, bool(pr['is_ai'])))
            
        # Calculate changes (Private matches always follow the DNP score >= 1 rule)
        changes = calculate_proportional_rating_change(players, is_private=True)
        
        # Persist changes
        for p in players:
            change = changes.get(p.user_id, 0)
            if change == 0: continue
            
            new_rating = p.rating + change
            
            if not p.is_ai:
                # 1. Update Config-Specific Rating
                conn.execute('''
                    INSERT INTO user_ratings (user_id, config_key, rating, games_played) VALUES (?, ?, ?, 1)
                    ON CONFLICT(user_id, config_key) DO UPDATE SET
                        rating = rating + ?,
                        games_played = COALESCE(user_ratings.games_played, 0) + 1
                ''', (p.user_id, config_key, new_rating, change))
                
                # 2. Update Global Rating (Avg of configs with > 100 rounds) & games_played
                conn.execute('UPDATE users SET games_played = games_played + 1 WHERE id = ?', (p.user_id,))
                recompute_global_user_rating(conn, p.user_id)
                
                # Update Wins
                max_score = max(p.score for p in players)
                if p.score == max_score and p.score > 0:
                    conn.execute('UPDATE users SET wins = wins + 1 WHERE id = ?', (p.user_id,))
            else:
                # Update AI bot rating in this match (so rematch is harder/easier)
                conn.execute('UPDATE private_match_players SET ai_rating = ? WHERE match_id = ? AND user_id = ?', (new_rating, match_id, p.user_id))

    def get_invites_for_user(self, username):
        conn = self.get_db()
        conn.row_factory = sqlite3.Row
        invites = conn.execute('''
            SELECT i.*, u.username as sender_name, m.parameters
            FROM match_invites i
            JOIN users u ON i.sender_id = u.id
            JOIN private_matches m ON i.match_id = m.id
            WHERE i.recipient_username = ? AND i.status = 'pending'
        ''', (username,)).fetchall()
        conn.close()
        
        results = []
        for inv in invites:
            d = dict(inv)
            d['parameters'] = json.loads(inv['parameters'])
            results.append(d)
        return results

private_match_manager = PrivateMatchManager()
