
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
import time
import json
import random
import threading
from spinner_set import SpinnerSet
from word_validator import word_validator
from db import get_db, get_db_connection, DB_PATH

GRACE_PERIOD = 5 * 24 * 60 * 60  # 5 days displayed as "Tournament Finalized" before next signup

class TournamentManager:
    def __init__(self, db_path=None):
        if db_path is None:
            self.db_path = DB_PATH
        else:
            self.db_path = db_path
        self.signup_duration = 7 * 24 * 60 * 60  # 1 week signup period
        self.turn_duration = 2 * 24 * 60 * 60    # 2 days per round
        self._lock = threading.Lock()

    def get_db(self):
        return get_db_connection(self.db_path, timeout=60.0, row_factory=sqlite3.Row)

    def get_current_tournament(self):
        conn = self.get_db()
        # Prefer any non-completed tournament first (signup or active)
        row = conn.execute(
            "SELECT * FROM tournaments WHERE status IN ('signup','active') ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            # Fall back to the most recent completed tournament (shown during grace period)
            row = conn.execute(
                "SELECT * FROM tournaments WHERE status = 'completed' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        conn.close()

        if not row:
            # No tournament at all — create the first one
            return self.create_new_tournament()

        return dict(row)

    def create_new_tournament(self):
        conn = self.get_db()
        params = SpinnerSet.generate_tournament_params()

        now = time.time()
        start_date = now + self.signup_duration

        cursor = conn.execute('''
            INSERT INTO tournaments (status, created_at, start_date, parameters)
            VALUES (?, ?, ?, ?)
        ''', ('signup', now, start_date, json.dumps(params)))

        tid = cursor.lastrowid
        conn.commit()
        conn.close()

        return self.get_tournament_by_id(tid)

    def get_tournament_by_id(self, tid):
        conn = self.get_db()
        row = conn.execute('SELECT * FROM tournaments WHERE id = ?', (tid,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def update_tournament_status(self):
        # Non-blocking lock acquisition ensures only ONE worker updates tournament state
        # while other concurrent requests return immediately without waiting or locking SQLite
        if not self._lock.acquire(blocking=False):
            return

        try:
            current = self.get_current_tournament()
            if not current:
                return

            now = time.time()
            status = current['status']

            if status == 'signup' and now >= current['start_date']:
                self.start_tournament(current['id'])
            elif status == 'active':
                self.check_and_heal_current_round(current['id'])
                self.update_matchup_winners(current['id'], current['current_round'])
                self.check_round_advancement(current['id'])
            elif status == 'completed':
                # Grace period: show "Tournament Finalized" for GRACE_PERIOD seconds after completion,
                # then automatically start a new signup period.
                completed_at = current.get('completed_at') or 0
                if completed_at and (now - completed_at) >= GRACE_PERIOD:
                    print(f"[Tournament] Grace period over for tournament {current['id']}. Creating next tournament.")
                    self.create_new_tournament()
            elif status == 'cancelled':
                # Cancelled tournaments should immediately spawn a new tournament signup cycle
                print(f"[Tournament] Tournament {current['id']} was cancelled. Creating next tournament.")
                self.create_new_tournament()
        except Exception as e:
            print(f"[Tournament] Error in update_tournament_status: {e}")
        finally:
            self._lock.release()

    def check_and_heal_current_round(self, tid):
        """Self-healing mechanism: ensures an active tournament always has a valid tournament_rounds row and matchups."""
        conn = self.get_db()
        try:
            t = conn.execute('SELECT status, current_round FROM tournaments WHERE id = ?', (tid,)).fetchone()
            if not t or t['status'] != 'active':
                return

            round_num = t['current_round'] or 1
            round_row = conn.execute(
                'SELECT end_time FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                (tid, round_num)
            ).fetchone()

            # If round record is missing or has an invalid end_time, regenerate immediately
            if not round_row or not round_row['end_time'] or round_row['end_time'] <= 0:
                print(f"[Tournament] HEALING: Round {round_num} for tournament {tid} is missing or incomplete. Generating now...")
                self.start_new_round(tid, round_num, conn=conn)
                conn.commit()
            else:
                # Also verify matchups exist for this round
                m_count = conn.execute(
                    'SELECT COUNT(*) FROM tournament_matchups WHERE tournament_id = ? AND round_number = ?',
                    (tid, round_num)
                ).fetchone()[0]
                if m_count == 0:
                    print(f"[Tournament] HEALING: Matchups missing for tournament {tid} round {round_num}. Generating...")
                    self.create_matchups(tid, round_num, conn)
                    conn.commit()
        except Exception as e:
            print(f"[Tournament] Error in check_and_heal_current_round: {e}")
        finally:
            conn.close()

    def update_matchup_winners(self, tid, round_number):
        conn = self.get_db()
        try:
            matchups = conn.execute('''
                SELECT * FROM tournament_matchups
                WHERE tournament_id = ? AND round_number = ?
            ''', (tid, round_number)).fetchall()
            
            scores = conn.execute('''
                SELECT user_id, score, submitted_at FROM tournament_scores
                WHERE tournament_id = ? AND round_number = ? AND submitted_at IS NOT NULL
            ''', (tid, round_number)).fetchall()
            
            score_dict = {row['user_id']: row for row in scores}
            
            all_complete = True
            has_changes = False

            for m in matchups:
                u1 = m['user1_id']
                u2 = m['user2_id']
                
                if u2 == -1:
                    if not m['winner_id']:
                        conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (u1, m['id']))
                        has_changes = True
                    continue
                if u1 == -1:
                    if not m['winner_id']:
                        conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (u2, m['id']))
                        has_changes = True
                    continue
                
                u1_submitted = u1 in score_dict
                u2_submitted = u2 in score_dict

                if u1_submitted and u2_submitted:
                    if not m['winner_id']:
                        row1 = score_dict[u1]
                        row2 = score_dict[u2]
                        s1 = row1['score']
                        s2 = row2['score']
                        
                        if s1 > s2:
                            w = u1
                        elif s2 > s1:
                            w = u2
                        else:
                            # Tiebreaker: earlier submission time
                            t1 = row1['submitted_at'] or 0
                            t2 = row2['submitted_at'] or 0
                            if t1 < t2:
                                w = u1
                            elif t2 < t1:
                                w = u2
                            else:
                                w = u1
                        
                        conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (w, m['id']))
                        has_changes = True
                else:
                    all_complete = False

            if has_changes:
                conn.commit()

            # Strict schedule: do not advance round early even if all matchups are complete.
            # Round advancement strictly waits for the round timer (round_info['end_time'])
            # via check_round_advancement().

        except Exception as e:
            print(f"[Tournament] Error updating matchup winners: {e}")
        finally:
            conn.close()

    def start_tournament(self, tid):
        conn = self.get_db()
        try:
            # Atomically check if tournament is still in signup status
            row = conn.execute('SELECT status FROM tournaments WHERE id = ?', (tid,)).fetchone()
            if not row or row['status'] != 'signup':
                return

            participants = conn.execute('SELECT user_id FROM tournament_participants WHERE tournament_id = ?', (tid,)).fetchall()
            user_ids = [p['user_id'] for p in participants]
            
            if len(user_ids) < 2:
                conn.execute('UPDATE tournaments SET status = ?, completed_at = ? WHERE id = ?', ('cancelled', time.time(), tid))
                conn.commit()
                return
                
            conn.execute('UPDATE tournament_participants SET status = "active" WHERE tournament_id = ?', (tid,))
            conn.execute('UPDATE tournaments SET status = "active", current_round = 1 WHERE id = ?', (tid,))
            conn.commit()
        finally:
            conn.close()

        # Generate Round 1 Board and matchups
        self.start_new_round(tid, 1)

    def start_new_round(self, tid, round_number, conn=None):
        should_close = False
        if conn is None:
            conn = self.get_db()
            should_close = True
            
        # Check if round already exists to prevent duplicate generation
        existing_round = conn.execute('SELECT round_number FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?', (tid, round_number)).fetchone()
        if existing_round:
            if should_close:
                conn.close()
            return

        tournament = self.get_tournament_by_id(tid)
        params = json.loads(tournament['parameters'])
        
        # Generate a board for this round
        dims = params.get('board_dimensions', '4x4')
        try:
            d_parts = dims.split('x')
            rows, cols = int(d_parts[0]), int(d_parts[1])
        except:
            rows, cols = 4, 4
            
        from board_generator import BoardGenerator
        bg = BoardGenerator()
        
        # USE UNIQUE SEEDING TO PREVENT BOARD REUSE ACROSS PROCESSES
        import random
        random.seed() 

        # Use tournament parameters
        # User Request: Bonus words should appear in ALL rooms, including tournaments
        target_format = params.get('board_format', 'Normal')
        if target_format.strip() == 'Mania':
            import random
            if random.random() < 0.33:
                mania_letter = random.choice('AEIOU')
            else:
                mania_letter = random.choice('BCDFGHJKLMNPQRSTVWXYZ')
            target_format = f"{mania_letter} Mania"
        dict_name = params.get('dictionary', 'NWL')
        use_aw_flag = bool(params.get('use_added_words', False))
        if '+ AW' in str(dict_name) or '+AW' in str(dict_name):
            use_aw_flag = True
            dict_name = str(dict_name).replace('+ AW', '').replace('+AW', '').strip()
        elif str(dict_name).upper() == 'AW':
            use_aw_flag = True
            dict_name = 'NWL'
        min_len_param = int(params.get('min_word_length', 3) or 3)
        
        # Get a bonus word of specified length from parameters (guaranteed >= min_word_length)
        try:
            bonus_len = max(min_len_param, int(params.get('bonus_word_length', 8)))
        except:
            bonus_len = max(min_len_param, 8)
            
        d_name_upper = str(dict_name).upper()
        if d_name_upper == 'CSW':
            word_validator.ensure_csw_loaded()
            words_pool = word_validator.csw_by_len.get(bonus_len, [])
            if not words_pool: words_pool = [w for w in getattr(word_validator, 'csw_words', []) if len(w) == bonus_len]
        else:
            words_pool = word_validator.nwl_by_len.get(bonus_len, [])
            if not words_pool: words_pool = [w for w in getattr(word_validator, 'nwl_words', []) if len(w) == bonus_len]
            
        # Filter out words containing 'ING' if the difficulty is Medium/Hard
        difficulty = params.get('difficulty', 'Medium')
        base_diff = SpinnerSet.strip_difficulty_pct(difficulty)
        if base_diff in ['Medium', 'Hard']:
            valid_words = [w for w in words_pool if 'ING' not in w.upper()]
            if not valid_words:
                valid_words = words_pool
        else:
            valid_words = words_pool
            
        if valid_words:
            is_checkerboard = 'checkerboard' in str(target_format).lower()
            if is_checkerboard:
                alt_words = [w for w in valid_words if bg._is_alternating_word(w)]
                if alt_words:
                    valid_words = alt_words
            bonus_word = random.choice(valid_words).upper()
        else:
            bonus_word = 'A' * bonus_len

        # Use tournament parameters
        target_range = params.get('word_count_range')
        if not target_range or target_range == 'None':
             target_range = SpinnerSet._spin_word_count(dict_name, min_len_param, difficulty, dims, use_added_words=use_aw_flag)
        else:
             if use_aw_flag and target_range in ['50-100', '100-200', '200-300']:
                 target_range = '300-400'
             elif not use_aw_flag and target_range == '400-500':
                 target_range = '300-400'
        
        try:
            res = bg.generate_board(
                dimensions=dims,
                bonus_word=bonus_word,
                word_count_range=target_range,
                dictionary=dict_name,
                board_format=target_format,
                min_word_length=min_len_param,
                difficulty=difficulty,
                use_added_words=use_aw_flag
            )
        except Exception as bg_err:
            print(f"[Tournament] Primary board generation failed: {bg_err}. Using emergency fallback...")
            try:
                res = bg.generate_board(
                    dimensions=dims,
                    bonus_word=bonus_word,
                    word_count_range=target_range,
                    dictionary=dict_name,
                    board_format=target_format,
                    min_word_length=min_len_param,
                    difficulty=difficulty,
                    is_emergency=True,
                    use_added_words=use_aw_flag
                )
            except Exception as em_err:
                print(f"[Tournament] Emergency board generation failed: {em_err}. Using hardcoded fallback grid...")
                # Extreme fallback: 4x4 grid guaranteed
                default_board = [['T', 'E', 'S', 'T'], ['W', 'O', 'R', 'D'], ['G', 'A', 'M', 'E'], ['P', 'L', 'A', 'Y']]
                res = (default_board, ["TEST", "WORD", "GAME", "PLAY"], None, "Normal", {}, 0.2, "TEST")
        
        if len(res) == 7:
            board, all_words_on_board, bonus_cell, updated_fmt, all_words_dict, uniqueness_ratio, final_bonus_word = res
        else:
            board, all_words_on_board, bonus_cell, updated_fmt, all_words_dict, uniqueness_ratio = res
            final_bonus_word = bonus_word
            
        bonus_word = final_bonus_word
        target_format = updated_fmt or target_format
        f_low = str(target_format).lower().strip()
        if not ('bonus letter' in f_low or f_low == 'bonus'):
            bonus_cell = None
        formatted_difficulty = SpinnerSet.format_difficulty_with_pct(difficulty, uniqueness_ratio)
        
        # Fact check word count range & min word length
        factual_min = min_len_param
        all_words_on_board = [w for w in (all_words_on_board or []) if len(w) >= factual_min]
        if all_words_on_board:
            actual_min = min(len(w) for w in all_words_on_board)
            if actual_min > factual_min:
                factual_min = actual_min
        if isinstance(all_words_dict, dict):
            all_words_dict = {w: p for w, p in all_words_dict.items() if len(w) >= factual_min}
        actual_wc = len(all_words_on_board)
        factual_range = SpinnerSet.get_factchecked_wc_range(actual_wc, use_added_words=use_aw_flag, dictionary=dict_name)
        word_validator.ensure_csw_loaded()
        csw_only_list = [w for w in all_words_on_board if word_validator.is_csw_only(w)]
        added_words_list = [w for w in all_words_on_board if word_validator.is_added_word(w)]
        counts_by_len = {
            '_round': round_number,
            '_total': actual_wc,
            '_min_len': factual_min,
            **{str(l): sum(1 for w in all_words_on_board if len(w) == l) for l in range(1, 31)}
        }

        now = time.time()
        # Allow turn duration override from parameters
        turn_dur = params.get('turn_duration', self.turn_duration)
        end_time = now + turn_dur
        
        conn.execute('''
            INSERT OR REPLACE INTO tournament_rounds (tournament_id, round_number, start_time, end_time, board_data)
            VALUES (?, ?, ?, ?, ?)
        ''', (tid, round_number, now, end_time, json.dumps({
            'board': board,
            'bonus_word': bonus_word,
            'all_words': all_words_on_board,
            'all_words_paths': all_words_dict if isinstance(all_words_dict, dict) else {},
            'csw_only_words': csw_only_list,
            'added_words': added_words_list,
            'total_counts_by_len': counts_by_len,
            'bonus_cell': bonus_cell,
            'board_format': target_format,
            'uniqueness_ratio': uniqueness_ratio,
            'difficulty': formatted_difficulty,
            'dictionary': f"{dict_name} + AW" if use_aw_flag else dict_name,
            'use_added_words': use_aw_flag,
            'word_count_range': factual_range,
            'min_word_length': factual_min,
            'bonus_word_length': len(bonus_word) if bonus_word else 0
        })))
        
        # 4. Generate Matchups for this round
        self.create_matchups(tid, round_number, conn)

        if should_close:
            conn.commit()
            conn.close()

    def create_matchups(self, tid, round_number, conn):
        # Clean any existing matchups for this round to prevent duplicates
        conn.execute('DELETE FROM tournament_matchups WHERE tournament_id = ? AND round_number = ?', (tid, round_number))

        # Get all active participants
        participants = conn.execute('''
            SELECT user_id FROM tournament_participants 
            WHERE tournament_id = ? AND status = 'active'
        ''', (tid,)).fetchall()
        
        user_ids = [p['user_id'] for p in participants]
        now = time.time()
        matchups = []

        # If round > 1 and odd number of active players, award BYE to best score from previous round
        if round_number > 1 and len(user_ids) % 2 != 0 and len(user_ids) > 1:
            placeholders = ','.join('?' for _ in user_ids)
            prev_scores = conn.execute(f'''
                SELECT user_id, score FROM tournament_scores
                WHERE tournament_id = ? AND round_number = ? AND user_id IN ({placeholders})
                ORDER BY score DESC, submitted_at ASC
            ''', [tid, round_number - 1] + user_ids).fetchall()

            bye_user_id = None
            if prev_scores:
                bye_user_id = prev_scores[0]['user_id']
            else:
                bye_user_id = random.choice(user_ids)

            user_ids.remove(bye_user_id)
            matchups.append((tid, round_number, bye_user_id, -1, now))

        random.shuffle(user_ids)
        for i in range(0, len(user_ids), 2):
            u1 = user_ids[i]
            u2 = user_ids[i+1] if i+1 < len(user_ids) else -1 # -1 denotes a bye
            matchups.append((tid, round_number, u1, u2, now))
            
        conn.executemany('''
            INSERT INTO tournament_matchups (tournament_id, round_number, user1_id, user2_id, created_at)
            VALUES (?, ?, ?, ?, ?)
        ''', matchups)

    def check_round_advancement(self, tid):
        conn = self.get_db()
        tournament = self.get_tournament_by_id(tid)
        if not tournament or tournament['status'] != 'active':
            conn.close()
            return

        round_num = tournament['current_round']
        
        round_info = conn.execute('''
            SELECT * FROM tournament_rounds 
            WHERE tournament_id = ? AND round_number = ?
        ''', (tid, round_num)).fetchone()
        
        if not round_info:
            conn.close()
            return
            
        now = time.time()
        if now >= round_info['end_time']:
            # Round over! Advance winners.
            self.advance_tournament(tid, round_num)
            
        conn.close()

    def advance_tournament(self, tid, round_num):
        conn = self.get_db()
        should_start_round = False
        next_round = round_num + 1
        try:
            # Check current_round atomically to prevent multiple threads advancing the same round
            t_row = conn.execute('SELECT status, current_round FROM tournaments WHERE id = ?', (tid,)).fetchone()
            if not t_row or t_row['status'] != 'active' or t_row['current_round'] != round_num:
                return

            # 1. Get all matchups for this round
            matchups = conn.execute('''
                SELECT * FROM tournament_matchups 
                WHERE tournament_id = ? AND round_number = ?
            ''', (tid, round_num)).fetchall()
            
            # 2. Get scores for this round
            scores = conn.execute('''
                SELECT user_id, score, submitted_at FROM tournament_scores
                WHERE tournament_id = ? AND round_number = ?
            ''', (tid, round_num)).fetchall()
            
            score_dict = {row['user_id']: row['score'] for row in scores}
            submit_time_dict = {row['user_id']: (row['submitted_at'] or 0) for row in scores}
            
            # 3. Process Matchups
            winners = []
            eliminated = []
            
            # Count total participants (active + previously eliminated) for accurate ranking
            total_participants = conn.execute('SELECT COUNT(*) FROM tournament_participants WHERE tournament_id = ?', (tid,)).fetchone()[0]

            for m in matchups:
                u1 = m['user1_id']
                u2 = m['user2_id']
                
                if u2 == -1 and u1 != -1:
                    # Bye! u1 advances automatically
                    winners.append(u1)
                    if m['winner_id'] != u1:
                        conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (u1, m['id']))
                    continue
                if u1 == -1 and u2 != -1:
                    # Bye! u2 advances automatically
                    winners.append(u2)
                    if m['winner_id'] != u2:
                        conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (u2, m['id']))
                    continue
                if u1 == -1 and u2 == -1:
                    continue
                    
                s1 = score_dict.get(u1, 0)
                s2 = score_dict.get(u2, 0)
                
                # Determine winner
                if s1 > s2:
                    w = u1
                elif s2 > s1:
                    w = u2
                else:
                    # TIE (or both 0): Earlier submission time wins tiebreaker
                    t1 = submit_time_dict.get(u1, 0)
                    t2 = submit_time_dict.get(u2, 0)
                    if t1 > 0 and (t2 == 0 or t1 < t2):
                        w = u1
                    elif t2 > 0 and (t1 == 0 or t2 < t1):
                        w = u2
                    else:
                        # Identical times or neither played
                        w = m['winner_id'] if m['winner_id'] in (u1, u2) else random.choice([u1, u2])

                winners.append(w)
                eliminated.append(u2 if w == u1 else u1)
                conn.execute('UPDATE tournament_matchups SET winner_id = ? WHERE id = ?', (w, m['id']))

            # Perform eliminations
            # final_rank = number of players still advancing + 1
            # e.g. 8-player tournament: Round 1 losers → rank 5, Round 2 losers → rank 3
            rank_for_eliminated = len(winners) + 1
            for uid in eliminated:
                conn.execute('''
                    UPDATE tournament_participants 
                    SET status = 'eliminated', final_rank = ?
                    WHERE tournament_id = ? AND user_id = ?
                ''', (rank_for_eliminated, tid, uid))
                
            # Check if tournament is over
            if len(winners) <= 1:
                final_results = []
                for w in winners:
                    final_results.append({'user_id': w, 'score': score_dict.get(w, 0)})
                self.complete_tournament(tid, final_results, conn=conn)
            else:
                should_start_round = True
                conn.execute('UPDATE tournaments SET current_round = ? WHERE id = ?', (next_round, tid))
                
            conn.commit()
        finally:
            conn.close()

        if should_start_round:
            self.start_new_round(tid, next_round)

    def get_user_matchup(self, tid, round_number, user_id):
        conn = self.get_db()
        row = conn.execute('''
            SELECT m.*, 
                   u1.username as u1_name, u2.username as u2_name,
                   u1.country_flag as u1_flag, u2.country_flag as u2_flag,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user1_id AND submitted_at IS NOT NULL) as u1_score,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user2_id AND submitted_at IS NOT NULL) as u2_score
            FROM tournament_matchups m
            LEFT JOIN users u1 ON m.user1_id = u1.id
            LEFT JOIN users u2 ON m.user2_id = u2.id
            WHERE m.tournament_id = ? AND m.round_number = ? AND (m.user1_id = ? OR m.user2_id = ?)
        ''', (tid, round_number, user_id, user_id)).fetchone()
        conn.close()
        
        if not row: return None
        
        res = dict(row)
        res['user_id'] = user_id
        # Determine who the opponent is
        if res['user1_id'] == user_id:
            res['opponent_id'] = res['user2_id']
            res['opponent_name'] = res['u2_name'] if res['user2_id'] != -1 else "BYE"
            res['opponent_flag'] = res['u2_flag'] if res['user2_id'] != -1 else ""
            res['my_flag'] = res['u1_flag']
            res['opponent_score'] = res['u2_score'] if res['user2_id'] != -1 else 0
            res['my_score'] = res['u1_score']
        else:
            res['opponent_id'] = res['user1_id']
            res['opponent_name'] = res['u1_name'] if res['user1_id'] != -1 else "BYE"
            res['opponent_flag'] = res['u1_flag'] if res['user1_id'] != -1 else ""
            res['my_flag'] = res['u2_flag']
            res['opponent_score'] = res['u1_score'] if res['user1_id'] != -1 else 0
            res['my_score'] = res['u2_score']
            
        return res

    def handle_user_banned(self, user_id, conn=None):
        """
        When a user is banned (or deleted) while participating in a tournament:
        1. For any active tournament, their opponent in the current round receives an automatic win (walkover/BYE).
           - The matchup is normalized to user1_id = opponent_id, user2_id = -1, winner_id = opponent_id.
           - The opponent remains active and will advance when the round concludes.
        2. In past rounds of an active tournament, replace the banned user with -1 so that matchup history
           and brackets are preserved without dangling foreign keys or broken pairs.
        3. Remove the banned user from tournament_participants and tournament_scores for active tournaments.
        4. For non-active tournaments (signup, completed, cancelled), clean up the banned user's entries.
        """
        should_close = False
        if conn is None:
            conn = self.get_db()
            should_close = True

        try:
            # 1. Process active tournaments
            active_tournaments = conn.execute(
                "SELECT id, current_round FROM tournaments WHERE status = 'active'"
            ).fetchall()

            for t in active_tournaments:
                tid = t['id']
                cur_round = t['current_round']

                matchups = conn.execute("""
                    SELECT id, round_number, user1_id, user2_id, winner_id
                    FROM tournament_matchups
                    WHERE tournament_id = ? AND (user1_id = ? OR user2_id = ?)
                """, (tid, user_id, user_id)).fetchall()

                for m in matchups:
                    mid = m['id']
                    r_num = m['round_number']
                    u1 = m['user1_id']
                    u2 = m['user2_id']
                    opp_id = u2 if u1 == user_id else u1

                    if r_num == cur_round:
                        if opp_id and opp_id > 0 and opp_id != user_id:
                            # Award opponent an automatic win / walkover BYE
                            conn.execute("""
                                UPDATE tournament_matchups
                                SET user1_id = ?, user2_id = -1, winner_id = ?
                                WHERE id = ?
                            """, (opp_id, opp_id, mid))
                            conn.execute("""
                                UPDATE tournament_participants
                                SET status = 'active'
                                WHERE tournament_id = ? AND user_id = ?
                            """, (tid, opp_id))
                        else:
                            # No valid opponent (banned user already had a BYE or both invalid)
                            conn.execute("DELETE FROM tournament_matchups WHERE id = ?", (mid,))
                    else:
                        # Prior round: preserve matchup row for bracket integrity, replace user with -1
                        new_u1 = -1 if u1 == user_id else u1
                        new_u2 = -1 if u2 == user_id else u2
                        new_winner = -1 if m['winner_id'] == user_id else m['winner_id']
                        conn.execute("""
                            UPDATE tournament_matchups
                            SET user1_id = ?, user2_id = ?, winner_id = ?
                            WHERE id = ?
                        """, (new_u1, new_u2, new_winner, mid))

                # Clean active tournament participants and scores for banned user
                conn.execute("DELETE FROM tournament_participants WHERE tournament_id = ? AND user_id = ?", (tid, user_id))
                conn.execute("DELETE FROM tournament_scores WHERE tournament_id = ? AND user_id = ?", (tid, user_id))

            # 2. Clean up non-active tournaments
            conn.execute("""
                DELETE FROM tournament_matchups
                WHERE tournament_id NOT IN (SELECT id FROM tournaments WHERE status = 'active')
                  AND (user1_id = ? OR user2_id = ? OR winner_id = ?)
            """, (user_id, user_id, user_id))
            conn.execute("DELETE FROM tournament_participants WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM tournament_scores WHERE user_id = ?", (user_id,))

            if should_close:
                conn.commit()
        except Exception as e:
            print(f"[Tournament] Error in handle_user_banned for user {user_id}: {e}")
            if should_close:
                conn.rollback()
            raise
        finally:
            if should_close:
                conn.close()

    def forfeit_turn(self, tid, round_number, user_id):
        """Mark user turn as done with 0 score (forfeit)"""
        if not self.has_user_turn(tid, user_id):
            return False
            
        conn = self.get_db()
        try:
            conn.execute('''
                INSERT OR REPLACE INTO tournament_scores (tournament_id, round_number, user_id, score, submitted_words, submitted_at, round_start_time)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (tid, round_number, user_id, 0, json.dumps([]), time.time(), time.time()))
            conn.commit()
            return True
        except Exception as e:
            print(f"[Tournament] Error forfeiting turn: {e}")
            return False
        finally:
            conn.close()

    def complete_tournament(self, tid, final_results, conn=None):
        should_close = False
        if conn is None:
            conn = self.get_db()
            should_close = True
            
        now = time.time()
        
        # Mark final ranks for survivors
        for idx, res in enumerate(final_results):
            conn.execute('''
                UPDATE tournament_participants 
                SET status = 'completed', final_rank = ?
                WHERE tournament_id = ? AND user_id = ?
            ''', (idx + 1, tid, res['user_id']))
            
        conn.execute('UPDATE tournaments SET status = ?, completed_at = ? WHERE id = ?', 
                    ('completed', now, tid))
        
        if should_close:
            conn.commit()
            conn.close()

    def get_all_matchups(self, tid, round_number):
        conn = self.get_db()
        rows = conn.execute('''
            SELECT m.*, 
                   u1.username as u1_name, u2.username as u2_name,
                   u1.country_flag as u1_flag, u2.country_flag as u2_flag,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user1_id AND submitted_at IS NOT NULL) as u1_score,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user2_id AND submitted_at IS NOT NULL) as u2_score
            FROM tournament_matchups m
            LEFT JOIN users u1 ON m.user1_id = u1.id
            LEFT JOIN users u2 ON m.user2_id = u2.id
            WHERE m.tournament_id = ? AND m.round_number = ?
            ORDER BY m.id ASC
        ''', (tid, round_number)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_all_tournament_matchups(self, tid):
        conn = self.get_db()
        rows = conn.execute('''
            SELECT m.*, 
                   u1.username as u1_name, u2.username as u2_name,
                   u1.country_flag as u1_flag, u2.country_flag as u2_flag,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user1_id AND submitted_at IS NOT NULL) as u1_score,
                   (SELECT score FROM tournament_scores WHERE tournament_id = m.tournament_id AND round_number = m.round_number AND user_id = m.user2_id AND submitted_at IS NOT NULL) as u2_score
            FROM tournament_matchups m
            LEFT JOIN users u1 ON m.user1_id = u1.id
            LEFT JOIN users u2 ON m.user2_id = u2.id
            WHERE m.tournament_id = ?
            ORDER BY m.round_number ASC, m.id ASC
        ''', (tid,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_history(self):
        conn = self.get_db()
        # Get winners of past tournaments (Final rank 1)
        # We also need their total score or final round score to display
        rows = conn.execute('''
            SELECT t.id, t.completed_at, t.current_round, u.username, u.country_flag, COALESCE(u.rating, 1200) as rating, tp.final_rank,
                   (SELECT score FROM tournament_scores ts 
                    WHERE ts.tournament_id = t.id AND ts.user_id = u.id AND ts.round_number = t.current_round) as winning_score
            FROM tournaments t
            JOIN tournament_participants tp ON t.id = tp.tournament_id
            JOIN users u ON tp.user_id = u.id
            WHERE t.status = 'completed' AND tp.final_rank = 1
            ORDER BY t.completed_at DESC
        ''').fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_winner_turn_data(self, tid, username):
        """Fetches the winner's finalized turn data for replay"""
        conn = self.get_db()
        conn.row_factory = sqlite3.Row
        
        # Get tournament info
        t = conn.execute('SELECT status, current_round, parameters FROM tournaments WHERE id = ?', (tid,)).fetchone()
        if not t or t['status'] != 'completed':
            conn.close()
            return None
        
        # Get user turn for the final round
        row = conn.execute('''
            SELECT ts.user_id, u.username, ts.score, ts.submitted_words, ts.submitted_at, ts.round_start_time,
                   r.board_data
            FROM tournament_scores ts
            JOIN users u ON ts.user_id = u.id
            JOIN tournament_rounds r ON ts.tournament_id = r.tournament_id AND ts.round_number = r.round_number
            WHERE ts.tournament_id = ? AND u.username = ? AND ts.round_number = ?
        ''', (tid, username, t['current_round'])).fetchone()
        
        conn.close()
        if not row: return None
        
        data = dict(row)
        data['parameters'] = json.loads(t['parameters'])
        if data.get('submitted_words'):
            data['submitted_words'] = json.loads(data['submitted_words'])
        if data.get('board_data'):
            data['board_data'] = json.loads(data['board_data'])
            
        return data

    def has_user_turn(self, tid, user_id):
        """Checks if it's currently the user's turn and they haven't played yet"""
        conn = self.get_db()
        tournament = self.get_tournament_by_id(tid)
        if not tournament or tournament['status'] != 'active':
            conn.close()
            return False
            
        round_num = tournament['current_round']
        
        # Check if user is active participant
        participant = conn.execute('''
            SELECT status FROM tournament_participants 
            WHERE tournament_id = ? AND user_id = ?
        ''', (tid, user_id)).fetchone()
        
        if not participant or participant['status'] != 'active':
            conn.close()
            return False
            
        # Check if user has a BYE this round (user2_id = -1 or user1_id = -1)
        bye_match = conn.execute('''
            SELECT 1 FROM tournament_matchups
            WHERE tournament_id = ? AND round_number = ? 
              AND ((user1_id = ? AND user2_id = -1) OR (user2_id = ? AND user1_id = -1))
        ''', (tid, round_num, user_id, user_id)).fetchone()
        if bye_match:
            conn.close()
            return False

        # Check if user has already submitted score for this round
        score = conn.execute('''
            SELECT 1 FROM tournament_scores 
            WHERE tournament_id = ? AND round_number = ? AND user_id = ? AND submitted_at IS NOT NULL
        ''', (tid, round_num, user_id)).fetchone()
        
        conn.close()
        return score is None

    def get_round_scores(self, tid, round_num):
        """Returns leaderboard for a specific round"""
        conn = self.get_db()
        conn.row_factory = sqlite3.Row
        rows = conn.execute('''
            SELECT ts.user_id, u.username, u.country_flag, COALESCE(u.rating, 1200) as rating, ts.score, ts.submitted_words, ts.submitted_at, ts.round_start_time,
                   (SELECT board_data FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?) as board_data
            FROM tournament_scores ts
            JOIN users u ON ts.user_id = u.id
            WHERE ts.tournament_id = ? AND ts.round_number = ?
            ORDER BY ts.score DESC
        ''', (tid, round_num, tid, round_num)).fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def get_tournament_standings(self, tid):
        """Returns list of all participants and their status"""
        conn = self.get_db()
        conn.row_factory = sqlite3.Row
        
        rows = conn.execute('''
            SELECT tp.user_id, u.username, u.country_flag, COALESCE(u.rating, 1200) as rating, tp.status, tp.final_rank
            FROM tournament_participants tp
            JOIN users u ON tp.user_id = u.id
            WHERE tp.tournament_id = ?
              AND u.username NOT LIKE 'AI_%'
            ORDER BY CASE WHEN tp.status = 'active' THEN 0 ELSE 1 END, tp.final_rank ASC, u.username ASC
        ''', (tid,)).fetchall()
        
        conn.close()
        return [dict(row) for row in rows]

tournament_manager = TournamentManager()
