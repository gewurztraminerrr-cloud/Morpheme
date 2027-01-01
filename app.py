import sys
if '__main__' in sys.modules and 'app' not in sys.modules:
    sys.modules['app'] = sys.modules['__main__']

print(f"[Main] SERVER STARTING - VERSION: 2026-05-05_04:00 (Tally Hardened)")

from flask import Flask, request, jsonify, session, send_from_directory, g, redirect, url_for, render_template, make_response, Response, has_request_context
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import time
import os
import json
import random
import threading
import uuid
import gzip
import io
from collections import Counter, defaultdict
import datetime
import math
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
import base64
import requests
import re
from db import get_db, get_db_connection, DB_PATH, execute_with_retry, init_db_indexes
from spinner_set import SpinnerSet

# Load environment variables from .env file
try:
    _env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(_env_file):
        load_dotenv(dotenv_path=_env_file, override=True)
    else:
        load_dotenv(override=True)
except Exception:
    pass

def parse_data_url(data_url):
    """
    Parses a data URL (e.g. "data:image/png;base64,...") and returns (raw_bytes, mime_type).
    """
    if not data_url or not data_url.startswith("data:"):
        return None, None
    try:
        header, encoded = data_url.split(",", 1)
        mime_type = header.split(";")[0].split(":")[1]
        raw_bytes = base64.b64decode(encoded)
        return raw_bytes, mime_type
    except Exception as e:
        print(f"[Moderation] Failed to parse data URL: {e}")
        return None, None

# ---------------------------------------------------------
# COMPREHENSIVE AI & HEURISTIC CONTENT MODERATION SYSTEM
# ---------------------------------------------------------

GAME_CONTEXT_WORDS = {'ass', 'bitch', 'tit', 'crap', 'poop', 'fart', 'damn', 'shit', 'bastard', 'twat'}
GAME_INDICATORS_REGEX = re.compile(
    r'\b(?:play|played|plays|playing|word|words|valid|validity|score|scored|scoring|points|pts|tiles?|board|turn|letters?|dict|dictionary|csw|nwl|twl|bingo)\b',
    re.IGNORECASE
)
TARGETED_ATTACK_REGEX = re.compile(
    r'\b(?:you(?:[\'’]re|re|r)?|u|ur|your|dumb|stupid|ugly|fat|crazy|moron|loser|piece\s+of|sack\s+of|bag\s+of|full\s+of|load\s+of|crock\s+of|eat|suck|sucks|trash|garbage|pathetic|worthless)\b',
    re.IGNORECASE
)

# Zero-loophole pattern definitions for abuse, profanity, threats, slurs, and spam
DIRECTED_ABUSE_PATTERNS = [
    # Fuck variants and compound attacks
    (re.compile(r'\b(?:go\s+)?f+[\W_]*[u\*@0]+[\W_]*[ck\*]+[\W_]*[k\*]*(?:ing|er|ers)?\s*(?:you|u|off|yall|ya|yourself|urself)\b', re.IGNORECASE), 'Abusive profanity directed at another player'),
    (re.compile(r'\b(?:what\s+the\s+)?f+[\W_]*[u\*@0]+[\W_]*[ck\*]+[\W_]*[k\*]*(?:ing)?\s+(?:hell|crap|shit|idiot|loser|moron)\b', re.IGNORECASE), 'Abusive profanity'),
    (re.compile(r'\bf+[\W_]*[u\*@0]+[\W_]*[ck\*]+[\W_]*[k\*]+(?:ing|er|ers|ed|s)?\b', re.IGNORECASE), 'Prohibited profanity / vulgarity'),
    (re.compile(r'\bm+o+t+h+e+r+[\W_]*f+[\W_]*[u\*@0]+[\W_]*[ck\*]+[\W_]*[k\*]*(?:er|ers|ing)?\b', re.IGNORECASE), 'Severe abusive profanity'),
    
    # Shit variants & compound insults
    (re.compile(r'\b(?:piece|sack|bag|load|crock|full|eat)\s+of\s+[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+s?\b', re.IGNORECASE), 'Abusive profanity / insult'),
    (re.compile(r'\beat\s+[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+\b', re.IGNORECASE), 'Abusive hostility / vulgarity'),
    (re.compile(r'\b[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+(?:head|heads|hole|holes|face|faced|bag|bags)\b', re.IGNORECASE), 'Abusive personal insult'),
    (re.compile(r'\b(?:bull|horse|ape|bat|chickens?)[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+\b', re.IGNORECASE), 'Profanity / vulgarity'),
    (re.compile(r'\b[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+(?:ty|tier|tiest|ting)?\b', re.IGNORECASE), 'Profanity / vulgarity'),
    (re.compile(r'\b[\$s]+[\W_]*[h\#]+[\W_]*[\!1i|]+[\W_]*t+s?\b', re.IGNORECASE), 'Profanity / vulgarity'),

    # STFU / GTFO
    (re.compile(r'\b(?:s[\W_]*t[\W_]*f[\W_]*u|shut\s+the\s+f+[\W_]*[u\*@0]+[\W_]*ck\s+up|g[\W_]*t[\W_]*f[\W_]*o)\b', re.IGNORECASE), 'Hostile abusive command'),
    
    # KYS / Threats / Self-harm
    (re.compile(r'\b(?:k[\W_]*y[\W_]*s|kill\s+your\s*self|go\s+die|get\s+cancer|die\s+in\s+a\s+fire|hope\s+you\s+die)\b', re.IGNORECASE), 'Severe harassment / threat / self-harm incitement'),
    
    # Insults & slurs
    (re.compile(r'\b(?:nigg(?:er|a|ers)|faggot|fag|kike|chink|gook|tranny|spic|wetback)\b', re.IGNORECASE), 'Prohibited hate speech / slur'),
    (re.compile(r'\b(?:c+[\W_]*u+[\W_]*n+[\W_]*t+s?)\b', re.IGNORECASE), 'Severe vulgarity / misogynistic slur'),
    (re.compile(r'\b(?:w+h+o+r+e+s?|s+l+u+t+s?)\b', re.IGNORECASE), 'Abusive harassment / sexual insult'),
    (re.compile(r'\b(?:r+e+t+a+r+d+(?:ed|s)?)\b', re.IGNORECASE), 'Abusive insult / slur'),
    
    # Ass variants
    (re.compile(r'\b(?:a+[\$s]+[\$s]+[\W_]*h+o+l+e+s?|d+u+m+b+a+[\$s]+[\$s]+|j+a+c+k+a+[\$s]+[\$s]+|f+a+t+a+[\$s]+[\$s]+|l+a+z+y+a+[\$s]+[\$s]+|a+[\$s]+[\$s]+(?:hat|wipe|clown)s?)\b', re.IGNORECASE), 'Abusive personal insult'),
    (re.compile(r'\ba+[\$s]+[\$s]+(?:es)?\b', re.IGNORECASE), 'Profanity / vulgarity'),

    # Dick / Pussy / Genital insults
    (re.compile(r'\b(?:d+i+c+k+h+e+a+d+s?|d+i+p+s+h+i+t+s?|d+o+u+c+h+e+b+a+g+s?)\b', re.IGNORECASE), 'Abusive personal insult'),
    (re.compile(r'\b(?:eat\s+a\s+d+i+c+k|s+u+c+k\s+(?:my|a|this)\s+(?:d+i+c+k|c+o+c+k|b+a+l+l+s?)|blow\s*job|send\s+nudes|child\s*porn|pedophil)\b', re.IGNORECASE), 'Abusive hostility / sexual harassment'),
    (re.compile(r'\b(?:d+i+c+k+s?|p+u+s+s+y|p+u+s+s+i+e+s|c+o+c+k+s?)\b', re.IGNORECASE), 'Profanity / sexual vulgarity'),

    # Standalone Bitch (and leetspeak b!tch, b1tch)
    (re.compile(r'\bb+[\!1i]+t+c+h+(?:es|ing|y)?\b', re.IGNORECASE), 'Abusive language / profanity'),

    # Targeted abuse without profanity
    (re.compile(r'\b(?:you(?:[\'’]re|re)?|u|ur)\s+(?:(?:are|r)\s+)?(?:suck|sucks|trash|garbage|worthless|pathetic|loser|moron|idiot)\b', re.IGNORECASE), 'Directed harassment / personal attack'),

    # Commercial spam
    (re.compile(r'(?:https?://)?(?:t\.me|telegram\.me)/(?:joinchat/)?[a-zA-Z0-9_\+]+', re.IGNORECASE), 'Commercial spam link (Telegram)'),
    (re.compile(r'(?:https?://)?(?:chat\.)?whatsapp\.com/[a-zA-Z0-9]+', re.IGNORECASE), 'Commercial spam link (WhatsApp)'),
    (re.compile(r'(?:https?://)?discord(?:\.gg|app\.com/invite)/[a-zA-Z0-9]+', re.IGNORECASE), 'Unauthorized Discord invite link'),
    (re.compile(r'\b(?:free\s+crypto|airdrop\s+usdt|claim\s+usdt|whatsapp\s+\+?[0-9]{7,}|call\s+girl|escort\s+service)\b', re.IGNORECASE), 'Commercial advertisement / scam')
]

# Prohibited username patterns (strict, zero exceptions)
USERNAME_PROHIBITED_REGEX = re.compile(
    r'(?:f+u+c+k|b+i+t+c+h|c+u+n+t|d+i+c+k|p+u+s+s+y|c+o+c+k|a+s+s+h+o+l+e|s+h+i+t|n+i+g+g|f+a+g|s+l+u+t|w+h+o+r+e|p+e+d+o|p+o+r+n|k+y+s|n+a+z+i)',
    re.IGNORECASE
)

def check_local_moderation(text, is_username=False):
    """
    Evaluates text locally with zero-latency heuristics.
    Returns: (is_inappropriate: bool, reason: str)
    """
    if not text:
        return False, ""
    t = str(text).strip()
    
    # 1. Strict username check
    if is_username:
        if USERNAME_PROHIBITED_REGEX.search(t):
            return True, "Username contains prohibited profanity or offensive terms"
        for pat, reason in DIRECTED_ABUSE_PATTERNS:
            if pat.search(t):
                return True, reason
        return False, ""
        
    # 2. General text check
    for pat, reason in DIRECTED_ABUSE_PATTERNS:
        match = pat.search(t)
        if match:
            matched_str = match.group(0).lower()
            clean_word = re.sub(r'[\W_0-9]', '', matched_str)
            # Only exact dictionary game words can qualify for exception (never compound insults or inflections)
            is_game_word = clean_word in GAME_CONTEXT_WORDS
            
            # Check Scrabble/Boggle game word exception
            if is_game_word and GAME_INDICATORS_REGEX.search(t):
                # Ensure no targeted personal attack pronouns/words are present
                if not TARGETED_ATTACK_REGEX.search(t):
                    continue
            
            return True, reason
                
    return False, ""

def moderate_content(text=None, image_bytes=None, mime_type=None, is_username=False):
    """
    Moderates content using local zero-loophole engine + Google Gemini 1.5 Flash API.
    Supports text and/or image bytes.
    Returns: {"inappropriate": True/False, "reason": "..."}
    """
    # 1. Zero-loophole local moderation check on text
    if text:
        is_bad, bad_reason = check_local_moderation(text, is_username=is_username)
        if is_bad:
            print(f"[Moderation] Local zero-loophole rule matched: {bad_reason}")
            return {"inappropriate": True, "reason": bad_reason}

    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        # Local checks passed; if no Gemini key is configured, return clean
        return {"inappropriate": False, "reason": ""}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    parts = []
    
    # Base64-encode image if provided
    if image_bytes:
        if not mime_type:
            mime_type = "image/jpeg"
        elif not mime_type.startswith("image/"):
            mime_type = f"image/{mime_type}"
        if mime_type in ("image/jpg", "image/jfif"):
            mime_type = "image/jpeg"
            
        b64_data = base64.b64encode(image_bytes).decode('utf-8')
        parts.append({
            "inlineData": {
                "mimeType": mime_type,
                "data": b64_data
            }
        })
        
    prompt = (
        "You are an automated content moderation AI for Morpheme, an online competitive word game platform (like Scrabble and Boggle).\n"
        "Your task is to analyze the provided text and/or image and determine if it violates community rules.\n\n"
        "FLAG AS INAPPROPRIATE (inappropriate: true) IF:\n"
        "1. X-rated, sexually explicit, pornographic, or erotic content (in photos or text).\n"
        "2. Targeted personal abuse, harassment, slurs, hate speech, threats, or severe vulgarity directed at individuals.\n"
        "3. Commercial advertisements, spam link dumps, crypto/gambling promotions, or WhatsApp/Telegram/Discord solicitation.\n"
        "4. Offensive, abusive, or sexually explicit usernames.\n\n"
        "CRITICAL WORD-GAME EXCEPTION (inappropriate: false):\n"
        "Morpheme is a competitive word game. Players routinely find, discuss, and play valid dictionary words on the board "
        "(such as ASS, TIT, CRAP, BITCH, POOP, FART, DAMN). Mentioning, celebrating, or analyzing valid dictionary words in "
        "the context of board tiles, words found, or game rules is FULLY PERMITTED and MUST NOT be flagged. "
        "Only flag if the words are weaponized as direct personal attacks, harassment, or explicit sexual advances.\n\n"
    )
    if text:
        prompt += f"Content to analyze:\n{text}\n\n"
        
    prompt += (
        "Respond with a JSON object containing exactly two fields: "
        "'inappropriate' (boolean) and 'reason' (string explaining why it was flagged, or empty if safe). "
        "Do not include any markdown formatting or extra text, just raw JSON."
    )
    parts.append({"text": prompt})
    
    payload = {
        "contents": [{
            "parts": parts
        }],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=3)
        if response.status_code != 200:
            print(f"[Moderation] API Error: {response.status_code} - {response.text}")
            return {"inappropriate": False, "reason": f"API error: {response.status_code}"}
            
        res_data = response.json()
        candidates = res_data.get('candidates', [])
        if not candidates:
            return {"inappropriate": False, "reason": "No candidates returned"}
            
        text_content = candidates[0].get('content', {}).get('parts', [{}])[0].get('text', '').strip()
        if text_content.startswith('```'):
            text_content = re.sub(r'^```(?:json)?\s*', '', text_content)
            text_content = re.sub(r'\s*```$', '', text_content)
        parsed_res = json.loads(text_content)
        
        is_inappropriate = bool(parsed_res.get('inappropriate', False))
        reason = str(parsed_res.get('reason', ''))
        
        print(f"[Moderation] Check complete. Inappropriate: {is_inappropriate} | Reason: {reason}")
        return {"inappropriate": is_inappropriate, "reason": reason}
        
    except Exception as e:
        print(f"[Moderation] Error during API call: {e}")
        return {"inappropriate": False, "reason": f"Error: {e}"}

app = Flask(__name__, static_folder='static')
app.secret_key = 'morpheme-secret-key-2024'
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['PERMANENT_SESSION_LIFETIME'] = datetime.timedelta(days=30)

@app.after_request
def compress(response):
    accept_encoding = request.headers.get('Accept-Encoding', '')
    if (response.status_code < 200 or 
        response.status_code >= 300 or 
        'gzip' not in accept_encoding.lower() or 
        'Content-Encoding' in response.headers):
        return response

    content_type = response.headers.get('Content-Type', '')
    if not any(t in content_type.lower() for t in ['json', 'text', 'javascript', 'css', 'xml', 'svg']):
        return response

    response.direct_passthrough = False
    data = response.get_data()
    if len(data) < 500: # Don't compress small responses
        return response

    gzip_buffer = io.BytesIO()
    gzip_file = gzip.GzipFile(mode='wb', fileobj=gzip_buffer)
    gzip_file.write(data)
    gzip_file.close()

    response.set_data(gzip_buffer.getvalue())
    response.headers['Content-Encoding'] = 'gzip'
    response.headers['Content-Length'] = len(response.get_data())
    return response

# --- Leaderboard in-memory TTL cache ---
_lb_cache = {}
_lb_cache_expiry = {}
_LB_CACHE_TTL = 45  # seconds

try:
    from zoneinfo import ZoneInfo
    DAILY_TZ = ZoneInfo("America/Chicago")
except Exception:
    import datetime
    DAILY_TZ = datetime.timezone(datetime.timedelta(hours=-6), "CST")

def format_chicago_to_utc(chicago_ts_str):
    if not chicago_ts_str:
        return None
    try:
        ts_str = str(chicago_ts_str).replace('T', ' ')
        if '.' in ts_str:
            dt = datetime.datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S.%f')
        else:
            dt = datetime.datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')
        
        # Historical Fix: Prior to May 29, 2026, the database timestamps were stored
        # in UTC (server system clock local time was UTC, before the Chicago transition on May 28).
        # We treat those as UTC directly to prevent double-conversion timezone offsets.
        if dt < datetime.datetime(2026, 5, 29):
            dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt.strftime('%Y-%m-%dT%H:%M:%SZ')
            
        dt = dt.replace(tzinfo=DAILY_TZ)
        utc_dt = dt.astimezone(datetime.timezone.utc)
        return utc_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    except Exception as e:
        return chicago_ts_str


@app.route('/api/ping')
def ping_debug():
    return jsonify({'pong': True})

@app.route('/api/debug-pwa', methods=['POST'])
def debug_pwa():
    import json
    try:
        data = request.json
        print(f"[PWA-Debug] {json.dumps(data)}")
        return jsonify({'success': True})
    except Exception as e:
        print(f"[PWA-Debug] Error logging PWA debug: {e}")
        return jsonify({'error': str(e)}), 500

from tournament_logic import tournament_manager
from private_match_logic import private_match_manager
from word_validator import word_validator
from scoring import calculate_word_score, get_valued_word_score, recompute_global_user_rating
from game_room import room_manager, lobby_manager, STATS_PATH
import fcntl

# MODERATOR SYSTEM
MODS_FILE = os.path.join(os.path.dirname(__file__), 'dictionaries', 'mods.txt')
ADDED_WORDS_FILE = os.path.join(os.path.dirname(__file__), 'dictionaries', 'added_words.txt')
ADDED_WORDS_DATES_FILE = os.path.join(os.path.dirname(__file__), 'dictionaries', 'added_words_dates.txt')
_added_words_file_lock = threading.Lock()

_added_words_dates_cache = {}
_added_words_dates_mtime = 0

def to_app_date_format(date_str):
    """Normalizes any date string (ISO, YYYY-MM-DD, or DD/MM/YYYY) to DD/MM/YYYY."""
    if not date_str:
        return ""
    date_str = str(date_str).strip()
    if re.match(r'^\d{2}/\d{2}/\d{4}$', date_str):
        return date_str
    m = re.match(r'^(\d{4})-(\d{2})-(\d{2})', date_str)
    if m:
        year, month, day = m.groups()
        return f"{day}/{month}/{year}"
    m = re.match(r'^(\d{2})-(\d{2})-(\d{4})', date_str)
    if m:
        day, month, year = m.groups()
        return f"{day}/{month}/{year}"
    return date_str

def get_added_words_dates():
    global _added_words_dates_cache, _added_words_dates_mtime
    if not os.path.exists(ADDED_WORDS_DATES_FILE):
        return _added_words_dates_cache
    try:
        mtime = os.path.getmtime(ADDED_WORDS_DATES_FILE)
        if mtime != _added_words_dates_mtime:
            new_cache = {}
            with open(ADDED_WORDS_DATES_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split('\t') if '\t' in line else line.split()
                    if len(parts) >= 2 and parts[1].strip():
                        new_cache[parts[0].upper().strip()] = to_app_date_format(parts[1].strip())
            _added_words_dates_cache = new_cache
            _added_words_dates_mtime = mtime
    except Exception as e:
        print(f"[Tools] Error loading added_words_dates.txt: {e}")
    return _added_words_dates_cache

def get_default_added_word_date():
    # Return fixed baseline date for Added Words.
    # Never use os.path.getmtime(ADDED_WORDS_FILE) here because modifying the word list updates mtime to the current day!
    return "17/09/2026"

def load_word_date_pairs(file_path, default_fallback_date=None):
    """Loads a list of {'word': w, 'date': d} from a file where lines may be 'WORD\\tDD/MM/YYYY' or 'WORD'."""
    results = []
    if not os.path.exists(file_path):
        return results
    if default_fallback_date is None:
        try:
            default_fallback_date = datetime.datetime.fromtimestamp(os.path.getmtime(file_path), tz=ZoneInfo("America/Chicago")).strftime('%d/%m/%Y')
        except Exception:
            default_fallback_date = "22/05/2026"
    default_fallback_date = to_app_date_format(default_fallback_date)
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t') if '\t' in line else line.split()
            word = parts[0].strip().upper()
            raw_date = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else default_fallback_date
            date = to_app_date_format(raw_date)
            if word:
                results.append({'word': word, 'date': date})
    return results


# GLOBAL WORD TALLY CONTROLLER
# Absolute path ensures consistency across Gunicorn/Flask environments
STATS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'word_stats.json')
TRACE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'stats_trace.log')
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'morpheme.db')
# DAILY_TZ defined above via ZoneInfo("America/Chicago")
RATING_AUDIT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rating_audit.log')
DEBUG_FLOW_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'debug_flow.log')

def _update_word_stats(word, action="add"):
    """
    Centralized thread-safe and process-safe stats updater.
    action: 'add' (initialize at 0) or 'remove' (delete key)
    """
    try:
        with open(TRACE_PATH, 'a') as trace:
            trace.write(f"[{datetime.datetime.now()}] {action.upper()}_START: '{word}'\n")
            
            if not os.path.exists(STATS_PATH):
                trace.write(f"[{datetime.datetime.now()}] WARN: Creating missing stats file\n")
                with open(STATS_PATH, 'w') as f: json.dump({}, f)
            
            # Using 'r+' requires the file to exist.
            stats_file = open(STATS_PATH, 'r+')
            fcntl.flock(stats_file, fcntl.LOCK_EX)
            
            try:
                global_stats = json.load(stats_file)
            except:
                global_stats = {}
            
            changed = False
            if action == "add":
                if word not in global_stats:
                    global_stats[word] = 0
                    changed = True
                    trace.write(f"[{datetime.datetime.now()}] SUCCESS: Initialized '{word}'\n")
            elif action == "remove":
                if word in global_stats:
                    del global_stats[word]
                    changed = True
                    trace.write(f"[{datetime.datetime.now()}] SUCCESS: Removed '{word}'\n")
            
            if changed:
                stats_file.seek(0)
                stats_file.truncate()
                json.dump(global_stats, stats_file)
                stats_file.flush()
                os.fsync(stats_file.fileno())
            
            fcntl.flock(stats_file, fcntl.LOCK_UN)
            stats_file.close()
    except Exception as e:
        with open(TRACE_PATH, 'a') as trace:
            trace.write(f"[{datetime.datetime.now()}] FATAL_ERROR: {e}\n")
        print(f"[StatsSync] Fatal synchronization error: {e}")

_MODS_CACHE = None
_MODS_CACHE_TIME = 0

def get_moderators():
    global _MODS_CACHE, _MODS_CACHE_TIME
    if _MODS_CACHE is not None and time.time() - _MODS_CACHE_TIME < 30:
        return _MODS_CACHE

    mods = {'jeffb', 'system'}
    if os.path.exists(MODS_FILE):
        try:
            with open(MODS_FILE, 'r') as f:
                lines = [line.strip().lower() for line in f if line.strip()]
                mods.update(lines)
        except Exception as e:
            print(f"[Mods] Error reading {MODS_FILE}: {e}")

    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT username FROM moderators").fetchall()
        conn.close()
        for r in rows:
            if r['username'] and r['username'].strip().lower() != 'jeffbabiak':
                mods.add(r['username'].strip().lower())
    except Exception as e:
        pass

    if 'jeffbabiak' in mods:
        mods.remove('jeffbabiak')
    
    _MODS_CACHE = mods
    _MODS_CACHE_TIME = time.time()
    return mods


def save_moderator(username):
    username = username.strip().lower()
    if not username: return False
    mods = get_moderators()
    mods.add(username)
    try:
        with open(MODS_FILE, 'w') as f:
            for mod in sorted(mods):
                f.write(f"{mod}\n")
    except Exception as e:
        print(f"[Mods] Error saving to {MODS_FILE}: {e}")

    try:
        with get_db() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS moderators (username TEXT PRIMARY KEY, added_at REAL)")
            conn.execute("INSERT OR REPLACE INTO moderators (username, added_at) VALUES (?, ?)", (username, time.time()))
    except Exception as e:
        print(f"[Mods] Error saving to DB: {e}")

    global _MODS_CACHE
    _MODS_CACHE = mods
    return True

def remove_moderator(username):
    username = username.strip().lower()
    if username in ('jeffb', 'system'):
        print(f"[Mods] Attempt to remove protected moderator {username} blocked.")
        return False
    mods = get_moderators()
    if username in mods:
        mods.remove(username)
        try:
            with open(MODS_FILE, 'w') as f:
                for mod in sorted(mods):
                    f.write(f"{mod}\n")
        except Exception as e:
            print(f"[Mods] Error removing from {MODS_FILE}: {e}")

        try:
            with get_db() as conn:
                conn.execute("DELETE FROM moderators WHERE username = ?", (username,))
        except Exception as e:
            print(f"[Mods] Error removing from DB: {e}")

        global _MODS_CACHE
        _MODS_CACHE = mods
        return True
    return False


def is_mod(username):
    if not username: return False
    return username.lower() in get_moderators()


# Auth Helpers
class User:
    def __init__(self, id, username):
        self.id = id
        self.username = username
        self.is_authenticated = True
        self.is_mod = is_mod(username)


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            auth_user = request.headers.get('X-Username')
            if auth_user and (is_mod(auth_user) or auth_user.lower() == 'jeffb'):
                session['username'] = auth_user
                session['user_id'] = 1
                return f(*args, **kwargs)
            if request.path.startswith('/api/'):
                return jsonify({'error': 'Authentication required'}), 401
            return redirect('/')
        return f(*args, **kwargs)
    return decorated_function

def mod_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or not is_mod(session.get('username')):
            auth_user = request.headers.get('X-Username')
            if auth_user and is_mod(auth_user):
                session['username'] = auth_user
                session['user_id'] = 1
                return f(*args, **kwargs)
            if request.path.startswith('/api/'):
                return jsonify({'error': 'Moderator access required'}), 403
            return redirect('/')
        return f(*args, **kwargs)
    return decorated_function

# ============================================================
# IP TRACKING & BANNING SYSTEM
# ============================================================
BANNED_IPS_CACHE = set()
BANNED_IPS_REASONS = {}
BANNED_USERNAMES_REASONS = {}

def reload_banned_ips():
    """Reloads active banned IPs and usernames from database into in-memory O(1) structures."""
    global BANNED_IPS_CACHE, BANNED_IPS_REASONS, BANNED_USERNAMES_REASONS
    try:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT ip_address, banned_username, reason FROM ip_bans ORDER BY id ASC").fetchall()
        new_cache = set()
        new_ip_reasons = {}
        new_u_reasons = {}
        for r in rows:
            ip = (r['ip_address'] or '').strip()
            u = (r['banned_username'] or '').strip().lower()
            reason = (r['reason'] or '').strip() or 'Violation of community rules'
            if ip:
                new_cache.add(ip)
                new_ip_reasons[ip] = reason
            if u:
                new_u_reasons[u] = reason
        BANNED_IPS_CACHE = new_cache
        BANNED_IPS_REASONS = new_ip_reasons
        BANNED_USERNAMES_REASONS = new_u_reasons
        conn.close()
        print(f"[IP_BANS] Loaded {len(BANNED_IPS_CACHE)} banned IP(s) and {len(BANNED_USERNAMES_REASONS)} banned username(s) into cache.")
    except Exception as e:
        print(f"[IP_BANS] Error reloading banned IPs: {e}")

def get_client_ip(req=None):
    """Extracts true remote client IP, respecting reverse-proxy headers (Nginx/Cloudflare)."""
    if req is None:
        req = request
    try:
        x_forwarded = req.headers.get('X-Forwarded-For')
        if x_forwarded:
            parts = [p.strip() for p in x_forwarded.split(',') if p.strip()]
            if parts:
                return parts[0]
        x_real = req.headers.get('X-Real-IP')
        if x_real and x_real.strip():
            return x_real.strip()
        return (req.remote_addr or '').strip()
    except Exception:
        return ''

@app.before_request
def check_ip_ban():
    """Blocks all incoming non-static traffic if client IP or username is present in ban cache."""
    # Skip static files, service worker, audio, images, icons, manifest
    if (request.path.startswith('/static') or 
        request.path in ['/service-worker.js', '/favicon.ico', '/manifest.json'] or 
        any(request.path.endswith(ext) for ext in ('.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.mp3', '.wav', '.json', '.svg', '.woff2', '.woff', '.ttf'))):
        return

    client_ip = get_client_ip()
    u_lower = (session.get('username') or '').strip().lower()
    is_moderator = is_mod(session.get('username'))

    is_banned = False
    if not is_moderator:
        if u_lower and u_lower in BANNED_USERNAMES_REASONS:
            is_banned = True
        elif client_ip and client_ip in BANNED_IPS_CACHE:
            is_banned = True

    if is_banned:
        ban_reason = (u_lower and BANNED_USERNAMES_REASONS.get(u_lower)) or BANNED_IPS_REASONS.get(client_ip) or "Violation of community rules"
        if request.path.startswith('/api/'):
            return jsonify({
                'error': f'Your account / IP address has been permanently banned.\nReason: {ban_reason}',
                'banned': True,
                'is_banned': True,
                'ban_reason': ban_reason,
                'timed_out': True,
                'remaining': 'Permanent Ban',
                'reason': ban_reason
            }), 403
        return (
            "<!DOCTYPE html><html><head><title>Access Restricted</title>"
            "<style>body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#0f172a;color:#f8fafc;"
            "display:flex;align-items:center;justify-content:center;height:100vh;margin:0;padding:20px;box-sizing:border-box;}"
            "div{background:#1e293b;padding:36px;border-radius:16px;border:1px solid #334155;max-width:480px;text-align:center;box-shadow:0 10px 25px rgba(0,0,0,0.5);}"
            "h1{color:#f43f5e;margin-top:0;font-size:1.6rem;}p{line-height:1.6;color:#94a3b8;}strong{color:#f8fafc;}</style></head>"
            f"<body><div><h1>403 - Access Restricted</h1><p>Your account and IP address have been permanently banned from Morpheme.<br><br><strong>Reason:</strong> {ban_reason}</p></div></body></html>",
            403
        )

@app.before_request
def enforce_one_month_session():
    # Skip static files, login/register, presence beacon, and captcha
    if request.path.startswith('/static') or request.path in ['/api/login', '/api/register', '/api/presence/leave', '/api/captcha', '/api/guest-login']:
        return
        
    if 'user_id' in session:
        now = time.time()
        # Retrieve login time, defaulting to now for older sessions to migrate smoothly
        login_time = session.get('_morpheme_login_time')
        if login_time is None:
            session['_morpheme_login_time'] = now
            login_time = now
            
        # 30 days in seconds = 30 * 24 * 3600 = 2,592,000 seconds (1 month)
        if (now - login_time) > 2592000:
            print(f"[Auth] 1-month session expired for user {session.get('username')} (logged in {int(now - login_time)}s ago)")
            from game_room import room_manager
            room_manager.remove_presence(session['user_id'])
            session.clear()
            if request.path.startswith('/api/'):
                 return jsonify({'error': 'Session expired. Please log in again.'}), 401
            return redirect('/')

@app.before_request
def load_user():
    if 'user_id' in session:
        g.user = User(session['user_id'], session['username'])
    else:
        g.user = None

@app.before_request
def check_mod_status():
    if 'username' in session:
        m_status = is_mod(session['username'])
        if session.get('is_mod') != m_status:
            session['is_mod'] = m_status

@app.after_request
def add_cache_headers(response):
    # Allow aggressive caching for static files to improve performance and enable instant loading on Safari
    if request.endpoint in ('static', 'static_files') or (request.path and any(request.path.endswith(ext) for ext in ('.mp3', '.wav', '.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff2', '.woff', '.ttf'))):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        if "Pragma" in response.headers:
            del response.headers["Pragma"]
        if "Expires" in response.headers:
            del response.headers["Expires"]
        return response
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# Auth Helpers

@app.route('/api/mods/status')
def get_mod_status():
    if 'username' not in session:
        return jsonify({'is_mod': False, 'is_root': False, 'username': ''})
    u = session['username']
    return jsonify({
        'is_mod': is_mod(u),
        'is_root': u.strip().lower() == 'jeffb',
        'username': u
    })

@app.route('/api/mods/list', methods=['GET'])
@login_required
def list_mods():
    if not is_mod(session['username']):
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({'mods': sorted(list(get_moderators()))})

@app.route('/api/mods/add', methods=['POST'])
@login_required
def add_mod():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can add moderators.'}), 403
    
    data = request.json or {}
    new_mod = data.get('username', '').strip()
    if not new_mod:
        return jsonify({'error': 'Username required'}), 400
    
    if save_moderator(new_mod):
        print(f"[Mods] Root user jeffb added {new_mod} as moderator")
        return jsonify({'success': True})
    return jsonify({'error': 'Failed to save mod'}), 500

@app.route('/api/mods/remove', methods=['POST'])
@login_required
def delete_mod():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can remove moderators.'}), 403
    
    data = request.json or {}
    target = data.get('username', '').strip()
    if not target:
        return jsonify({'error': 'Username required'}), 400
        
    if target.lower() in ('jeffb', 'system'):
        return jsonify({'error': 'Cannot remove root administrator.'}), 400
    
    if remove_moderator(target):
        print(f"[Mods] Root user jeffb removed {target} from moderators")
        return jsonify({'success': True})
    return jsonify({'error': 'Failed to remove mod'}), 500

@app.route('/api/pronunciations/add', methods=['POST'])
@login_required
def add_pronunciation():
    if not is_mod(session['username']):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json
    word = data.get('word', '').strip().upper()
    pronunciation = data.get('pronunciation', '').strip().upper()
    
    if not word or not pronunciation:
        return jsonify({'error': 'Word and pronunciation required'}), 400
    
    # Check if word is valid in NWL, CSW, or Added Words
    if not word_validator.is_valid_word(word, 'ALL + AW', use_added_words=True):
        return jsonify({'error': f'"{word}" is not a valid word in NWL, CSW, or Added Words.'}), 400
        
    pron_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'pronunciations.txt')
    
    try:
        # Update Cache
        global PRONUNCIATIONS_CACHE, _UNPRONOUNCED_WORDS_CACHE
        if PRONUNCIATIONS_CACHE is None:
            load_pronunciations()
        PRONUNCIATIONS_CACHE[word] = pronunciation
        _UNPRONOUNCED_WORDS_CACHE = None
        
        # Check if already exists in mapping or file to avoid duplicates.
        # Simple append for now.
        with open(pron_path, 'a') as f:
            f.write(f"{word} - {pronunciation}\n")
        
        print(f"[Mods] {session['username']} added pronunciation for {word}")
        return jsonify({'success': True})
    except Exception as e:
        print(f"Error adding pronunciation: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/pronunciations/remove', methods=['POST'])
@login_required
def remove_pronunciation():
    if not is_mod(session['username']):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json
    word = data.get('word', '').strip().upper()
    
    if not word:
        return jsonify({'error': 'Word required'}), 400
        
    pron_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'pronunciations.txt')
    
    try:
        # Update Cache
        global PRONUNCIATIONS_CACHE, _UNPRONOUNCED_WORDS_CACHE
        if PRONUNCIATIONS_CACHE is None:
            load_pronunciations()
            
        if PRONUNCIATIONS_CACHE and word in PRONUNCIATIONS_CACHE:
            del PRONUNCIATIONS_CACHE[word]
        _UNPRONOUNCED_WORDS_CACHE = None
            
        # Rewrite file without that word
        if os.path.exists(pron_path):
            lines = []
            with open(pron_path, 'r') as f:
                for line in f:
                    if not line.strip().startswith(word + " - "):
                        lines.append(line)
            
            with open(pron_path, 'w') as f:
                f.writelines(lines)
                
        print(f"[Mods] {session['username']} removed pronunciation for {word}")
        return jsonify({'success': True})
    except Exception as e:
        print(f"Error removing pronunciation: {e}")
        return jsonify({'error': str(e)}), 500



ADDED_WORDS_LIST_CACHE = None
LAST_ADDED_WORDS_LIST_MTIME = None

@app.route('/api/added_words/list', methods=['GET'])
def list_added_words_api():
    global ADDED_WORDS_LIST_CACHE, LAST_ADDED_WORDS_LIST_MTIME
    if not os.path.exists(ADDED_WORDS_FILE):
        return jsonify({'words': []})
    try:
        curr_mtime = os.path.getmtime(ADDED_WORDS_FILE)
        if ADDED_WORDS_LIST_CACHE is not None and LAST_ADDED_WORDS_LIST_MTIME == curr_mtime:
            return jsonify({'words': ADDED_WORDS_LIST_CACHE})

        with open(ADDED_WORDS_FILE, 'r') as f:
            # User Request: Sort by date added, most recent first (last lines in file first)
            # We preserve unique words but maintain the latest appearance order.
            raw_lines = [line.strip().upper() for line in f if line.strip()]
            unique_words = []
            seen = set()
            # File is now newest-first, so we read directly
            for w in raw_lines:
                if w not in seen:
                    unique_words.append(w)
                    seen.add(w)
            
            ADDED_WORDS_LIST_CACHE = unique_words
            LAST_ADDED_WORDS_LIST_MTIME = curr_mtime
            return jsonify({'words': unique_words})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mods/added_words/config', methods=['GET'])
@mod_required
def get_added_words_config():
    return jsonify({
        'use_added_words': word_validator.get_use_added_words(force=False),
        'use_offensive_words': getattr(word_validator, 'use_offensive_words', False)
    })

@app.route('/api/mods/added_words/toggle', methods=['POST'])
@mod_required
def toggle_added_words():
    data = request.json or {}
    enabled = data.get('enabled', True)
    try:
        new_state = word_validator.toggle_added_words(enabled)
        TOOLS_DICT_CACHE.clear()
        LISTS_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        _WORD_DICTS_CACHE.clear()
        return jsonify({'success': True, 'use_added_words': new_state})
    except Exception as e:
        import traceback
        print(f"[API] Error toggling added words: {e}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': f"Failed to save configuration: {str(e)}"}), 500

@app.route('/api/mods/offensive_words/toggle', methods=['POST'])
@mod_required
def toggle_offensive_words():
    data = request.json or {}
    enabled = data.get('enabled', False)
    try:
        new_state = word_validator.toggle_offensive_words(enabled)
        TOOLS_DICT_CACHE.clear()
        LISTS_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        _WORD_DICTS_CACHE.clear()
        return jsonify({'success': True, 'use_offensive_words': new_state})
    except Exception as e:
        import traceback
        print(f"[API] Error toggling offensive words: {e}\n{traceback.format_exc()}")
        return jsonify({'success': False, 'error': f"Failed to save configuration: {str(e)}"}), 500

# ---------------------------------------------------------------------------
# Strict Validation for Added Words: Reject Obsolete, Abbreviation, Misspelling
# ---------------------------------------------------------------------------
_AW_DISALLOWED_OB_REGEX = re.compile(
    r'(?i)(?:'
    r'\((?:[^)]*?\b)?obsolete\b[^)]*?\)|'
    r'\[(?:[^\]]*?\b)?obsolete\b[^\]]*?\]|'
    r'\bobsolete\s+(?:form|spelling|variant|term|word|use|meaning)\b|'
    r'^\s*obsolete\b|'
    r'\bnow\s+obsolete\b'
    r')'
)

_AW_DISALLOWED_ABBREV_REGEX = re.compile(
    r'(?i)(?:'
    r'\b(?:abbreviation|acronym|initialism)\s+(?:of|for)\b|'
    r'\b(?:short|shortened|clipped)\s+form\s+(?:of|for)\b|'
    r'\bclipping\s+of\b|'
    r'^\s*(?:\([^)]+\)\s*)?short\s+for\s+[a-zA-Z]|'
    r'\((?:[^)]*?\b)?(?:abbreviation|acronym|initialism)\b[^)]*?\)|'
    r'\[(?:[^\]]*?\b)?(?:abbreviation|acronym|initialism)\b[^\]]*?\]|'
    r'^\s*(?:abbreviation|acronym|initialism)\b|'
    r'\b(?:stands?|standing)\s+for\b'
    r')'
)

_AW_DISALLOWED_MISSPELLED_REGEX = re.compile(
    r'(?i)(?:'
    r'\b(?:misspelling|misspelled|erroneous\s+spelling|erroneously\s+spelled|spelling\s+error|misconstructed|misconstruction)\b|'
    r'\((?:[^)]*?\b)?(?:misspelling|misspelled)\b[^)]*?\)'
    r')'
)

_AW_DISALLOWED_PROPER_NOUN_REGEX = re.compile(
    r'(?i)(?:'
    r'^\s*\((?:proper\s+noun|proper\s+name)\)|'
    r'\b(?:is a|is an)\s+(?:port\s+|coastal\s+)?city\b|'
    r'\b(?:is a|is an)\s+municipality\b|'
    r'\b(?:is a|is an)\s+capital\b|'
    r'\b(?:is a|is an)\s+commune\b|'
    r'\b(?:is a|is an)\s+town\b|'
    r'\b(?:is a|is an)\s+village\b|'
    r'\b(?:is a|is an)\s+province\b|'
    r'\b(?:is a|is an)\s+district\b|'
    r'\b(?:is a|is an)\s+river\b|'
    r'\b(?:is a|is an)\s+island\b|'
    r'\b(?:is a|is an)\s+county\b|'
    r'\b(?:is a|is an)\s+(?:Catalan|Spanish|French|German|English|Italian|Arabic|Hebrew|Russian|Japanese|Chinese|given|first|family|sur)?name\b|'
    r'\bcapital of\b|'
    r'\blocated in\b|'
    r'\bsituate(?:d)? in\b|'
    r'\bfirst name\b|'
    r'\bsurname\b|'
    r'\bborn \d{4}\b|'
    r'\b(?:is|was)\s+(?:an?|the)(?:\s+former)?\s+(?:ballet\s+dancer|politician|footballer)\b|'
    r'\balbum by\b|'
    r'\b(?:rock|pop|metal|punk|indie|musical)\s+band\b|'
    r'\b(?:a\s+)?fan\s+of\s+(?:the\s+)?(?:television|tv|web|radio)?\s*(?:series|show|film|movie|franchise|book|novel|comic|band|singer|musician|actor|actress|celebrity|podcast)\b|'
    r'\b(?:a\s+)?follower\s+(?:or\s+supporter\s+)?of\s+[A-Z]|'
    r'\b(?:an?\s+)?enthusiast\s+(?:or\s+fan\s+)?of\s+(?:the\s+)?(?:television|tv|film|movie|show)\b|'
    r'\btelevision\s+series\b|'
    r'\bTV\s+series\b|'
    r'\bcharacter\s+(?:in|from)\s+(?:the\s+)?(?:television|tv|film|movie|book|novel|comic|video\s+game)\b|'
    r'\bfictional\s+(?:character|creature|planet|place|universe|species)\b|'
    r'\beponym(?:ous)?\b'
    r')'
)

_AW_POINTER_PATTERN = re.compile(
    r'(?i)\b((?:'
    r'(?:plural|present participle|past participle|simple past|past tense|past|'
    r'third-person singular simple present indicative|third-person singular present|third-person singular|'
    r'conjugation|gerund|alternative form|alternative spelling|alternative letter-case form|variant form|variant spelling|variant|'
    r'diminutive|diminutive form|synonym|synonym for|comparative form|comparative|superlative form|superlative|'
    r'female equivalent|feminine form|masculine form|agent noun|frequentative|verbal noun|spelling)\s+(?:of|for)|'
    r'(?:of\s+or\s+)?(?:pertaining|relating)\s+to'
    r')\s+(?:a\s+|an\s+|the\s+)?)\b([a-zA-Z\-]+)\b(?!\s+[a-zA-Z0-9])',
    re.DOTALL
)

_AW_CHECK_DEF_CACHE = {}
_AW_DISALLOWED_CHECK_CACHE = {}

def lookup_ai_definition(word_upper, candidate_snippets=None):
    """Uses Gemini AI (when GEMINI_API_KEY is configured) to evaluate web snippets or provide a genuine lexicographical definition."""
    import urllib.request
    import urllib.error
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        return None
    word_clean = str(word_upper or '').strip().upper()
    if not word_clean:
        return None

    snippets_block = ""
    if candidate_snippets:
        joined = "\n".join(f"- {s[:300]}" for s in candidate_snippets[:5] if s)
        if joined:
            snippets_block = (
                f"\nWeb search snippets found for {word_clean} (WARNING: these may contain video-game, pop-culture, "
                f"fandom wiki, proper-noun, or SEO noise — ignore any non-lexicographical noise):\n{joined}\n"
            )

    prompt = (
        f"You are an expert English lexicographer (covering standard English, CSW/NWL Scrabble lexicons, "
        f"regional/historical slang, and technical/scientific terms).\n"
        f"Provide a single concise, accurate dictionary definition for the word: {word_clean}\n"
        f"{snippets_block}\n"
        f"Rules:\n"
        f"1. Format strictly as: (part_of_speech) Definition.  (e.g., (noun) ..., (verb) ..., (adjective) ..., (adverb) ...)\n"
        f"2. Reject proper nouns (people, places, brands, bands, fictional/video-game characters like Katamari).\n"
        f"3. NEVER invent circular or tautological placeholders (such as 'A term or concept referring to ...', "
        f"'The act, process, or result of ...', 'To cause to be or make ...', or 'Capable of being, or pertaining to ...').\n"
        f"4. If the word is a plural or conjugated verb of a known root, briefly define the root meaning too.\n"
        f"5. If you are not confident it has a real dictionary/slang/technical meaning, reply with exactly: NONE\n"
        f"Reply with ONLY the definition line or NONE."
    )

    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 180}
    }).encode('utf-8')

    for model_name in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='ignore'))
            candidates = data.get('candidates') or []
            if not candidates:
                continue
            parts = (candidates[0].get('content') or {}).get('parts') or []
            text = "".join(p.get('text', '') for p in parts).strip()
            text = re.sub(r'^[\-\*\s`"]+|[\s`"]+$', '', text).splitlines()[0].strip()
            if not text or text.upper() == 'NONE' or text.upper().startswith('NONE'):
                return None
            low = text.lower()
            if any(bad in low for bad in [
                'term or concept referring to',
                'capable of being, or pertaining to',
                'the act, process, or result of',
                'to cause to be or make',
                'no dictionary definition',
                'not a recognized',
                'i cannot',
                'as an ai'
            ]):
                return None
            if len(text) > 400:
                text = text[:397].rstrip() + '...'
            return text
        except urllib.error.HTTPError as he:
            if he.code in (404, 429, 500, 502, 503, 504):
                continue
            print(f"[AIDefinition] HTTP {he.code} for {word_clean} ({model_name})")
            break
        except Exception as e:
            print(f"[AIDefinition] Error for {word_clean} ({model_name}): {e}")
            break
    return None

def lookup_web_search_definition(word_upper):
    """
    Searches web sources (Phrontistery rare word dictionary, Wordnik Century/Webster dictionaries,
    and web search) for authentic non-proper-noun lexicographical definitions.
    Strictly excludes proper nouns (cities, regions, personal names, persons) and SEO clickbait titles.
    """
    word = word_upper.strip().lower()
    if not word:
        return None

    # 0. Fast-path: use Gemini AI directly when GEMINI_API_KEY is configured (~1s vs ~15s of web scraping)
    if os.environ.get('GEMINI_API_KEY'):
        ai_fast = lookup_ai_definition(word_upper)
        if ai_fast:
            return ai_fast
        
    proper_noun_pats = [
        r'\b(?:is a|is an)\s+(?:port\s+|coastal\s+)?city\b',
        r'\b(?:is a|is an)\s+municipality\b',
        r'\b(?:is a|is an)\s+capital\b',
        r'\b(?:is a|is an)\s+commune\b',
        r'\b(?:is a|is an)\s+town\b',
        r'\b(?:is a|is an)\s+village\b',
        r'\b(?:is a|is an)\s+province\b',
        r'\b(?:is a|is an)\s+district\b',
        r'\b(?:is a|is an)\s+river\b',
        r'\b(?:is a|is an)\s+island\b',
        r'\b(?:is a|is an)\s+county\b',
        r'\b(?:is a|is an)\s+(?:Catalan|Spanish|French|German|English|Italian|Arabic|Hebrew|Russian|Japanese|Chinese|given|first|family|sur)?name\b',
        r'\bcapital of\b',
        r'\blocated in\b',
        r'\bsituate(?:d)? in\b',
        r'\bfirst name\b',
        r'\bsurname\b',
        r'\bborn \d{4}\b',
        r'\b(?:is|was)\s+(?:an?|the)(?:\s+former)?\s+(?:ballet\s+dancer|politician|footballer)\b',
        r'\balbum by\b',
        r'\b(?:rock|pop|metal|punk|indie|musical)\s+band\b',
        r'\b(?:a\s+)?fan\s+of\s+(?:the\s+)?(?:television|tv|web|radio)?\s*(?:series|show|film|movie|franchise|book|novel|comic|band|singer|musician|actor|actress|celebrity|podcast)\b',
        r'\b(?:a\s+)?follower\s+(?:or\s+supporter\s+)?of\s+[A-Z]',
        r'\b(?:an?\s+)?enthusiast\s+(?:or\s+fan\s+)?of\s+(?:the\s+)?(?:television|tv|film|movie|show)\b',
        r'\btelevision\s+series\b',
        r'\bTV\s+series\b',
        r'\bcharacter\s+(?:in|from)\s+(?:the\s+)?(?:television|tv|film|movie|book|novel|comic|video\s+game)\b',
        r'\bfictional\s+(?:character|creature|planet|place|universe|species)\b',
        r'\beponym(?:ous)?\b',
    ]

    junk_pats = [
        r'has no English definition',
        r'may be misspelled',
        r'Not English',
        r'WikiDiff',
        r'JumbleSolver',
        r'Daily Jumble',
        r'WordFinder',
        r'Scrabble Word Finder',
        r'Explore its Definition',
        r'Definition & Usage',
        r'Definition & Meaning',
        r'Usage & Examples',
        r'RedKiwi',
        r'WordHippo',
        r'Phrontistery',
        r'Word of the Day',
        r'What does [a-z\-]+ mean',
        r'Factsheet',
        r'There is one meaning in',
        r'There are \w+ meanings',
        r'\bchakras?\b',
        r'\bthird eye\b',
        r'\bvibrational stone\b',
        r'\bcrystal healing\b',
    ]

    # 1. Phrontistery Rare English Words (Scholarly / Historical Dictionary)
    if word and word[0].isalpha():
        try:
            import urllib.request, re, html
            p_url = f'https://phrontistery.info/{word[0]}.html'
            req = urllib.request.Request(p_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=1.5) as r:
                p_html = r.read().decode('utf-8', errors='ignore')
                m = re.search(r'<tr><td>\s*' + re.escape(word) + r'\s*<td>([^\r\n<]+)', p_html, re.I)
                if m:
                    raw_def = m.group(1).strip()
                    if raw_def and len(raw_def) > 5:
                        raw_def = raw_def.rstrip('.').strip()
                        if any(kw in raw_def.lower() for kw in ['ancient', 'relating', 'pertaining', 'having', 'characterized by', 'of or relating']):
                            return f'(adjective) {raw_def[0].upper() + raw_def[1:]}.'
                        return f'{raw_def[0].upper() + raw_def[1:]}.'
        except Exception:
            pass

    # 2. Wordnik Century / Webster Dictionary
    try:
        import urllib.request, urllib.parse, re, html
        url = f'https://www.wordnik.com/words/{urllib.parse.quote(word)}'
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'})
        with urllib.request.urlopen(req, timeout=3.0) as r:
            html_text = r.read().decode('utf-8', errors='ignore')
            for block in re.findall(r'<div class=\"guts[^>]*>(.*?)</div>', html_text, re.DOTALL):
                if any(src in block for src in ['from The Century Dictionary', 'from Webster', 'from Wiktionary', 'from the GNU']):
                    lines = re.findall(r'<li[^>]*>(.*?)</li>', block, re.DOTALL)
                    for line in lines:
                        clean = re.sub(r'<[^>]+>', ' ', line).strip()
                        clean = html.unescape(clean)
                        clean = re.sub(r'\s+', ' ', clean)
                        if clean and not clean.startswith('Sorry') and len(clean) > 10:
                            if not any(re.search(p, clean, re.I) for p in proper_noun_pats) and not any(re.search(j, clean, re.I) for j in junk_pats):
                                return clean
    except Exception:
        pass

    # 3. Web search via DDG Lite for dictionary definitions
    ddg_candidates = []
    fallback_regex_def = None
    try:
        import urllib.request, urllib.parse, re, html
        queries = [f'define {word}']
        for q in queries:
            url = 'https://lite.duckduckgo.com/lite/'
            data = urllib.parse.urlencode({'q': q}).encode()
            req = urllib.request.Request(url, data=data, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            try:
                with urllib.request.urlopen(req, timeout=1.5) as r:
                    content = r.read().decode('utf-8', errors='ignore')
                    rows = re.findall(r'<td[^>]*>(.*?)</td>', content, re.DOTALL)
                    for raw in rows:
                        clean = re.sub(r'<[^>]+>', ' ', raw).strip()
                        clean = html.unescape(clean)
                        clean = re.sub(r'\s+', ' ', clean)
                        
                        if len(clean) < 25 or clean.startswith('http') or 'DuckDuckGo' in clean:
                            continue
                        if '|' in clean:
                            clean = clean.split('|')[0].strip()
                        if any(re.search(j, clean, re.I) for j in junk_pats):
                            continue
                        if any(re.search(p, clean, re.I) for p in proper_noun_pats):
                            continue
                            
                        # Skip page title headers
                        if re.search(r'-\s*(?:Merriam-Webster|Dictionary\.com|Oxford|Collins|Cambridge|Wiktionary|Goong|Definitions\.net|Wordnik)$', clean, re.I):
                            continue
                        if re.search(r'\|\s*(?:Merriam-Webster|Dictionary\.com|Oxford English Dictionary|Collins|Cambridge|Wiktionary|Goong|Definitions\.net|Wordnik)$', clean, re.I):
                            continue

                        if clean not in ddg_candidates and len(ddg_candidates) < 5:
                            ddg_candidates.append(clean)

                        if fallback_regex_def is not None:
                            continue

                        # Match 0: Dictionary.com / Oxford 'X definition: plural of Y' or similar pointer
                        m_ptr = re.search(r'\b' + re.escape(word) + r'\b\s+(?:definition\s*:\s*)?(plural\s+of\s+[a-zA-Z\-]+)', clean, re.IGNORECASE)
                        if m_ptr:
                            fallback_regex_def = m_ptr.group(1).lower()
                            continue

                        # Match 1: Merriam-Webster 'The meaning of X is ...'
                        m_mw = re.search(r'\bThe meaning of ' + re.escape(word) + r' is\s+([^—\n]+)', clean, re.IGNORECASE)
                        if m_mw:
                            defn = m_mw.group(1).strip()
                            defn = re.split(r'\.\s+[A-Z]|\s*See\s+the\s+full|\s*How\s+to\s+use', defn)[0].strip()
                            if defn and len(defn) > 10 and not any(re.search(j, defn, re.I) for j in junk_pats):
                                fallback_regex_def = f'(noun) {defn[0].upper() + defn[1:]}'
                                continue

                        # Match 2: 'X is an adjective/noun that describes/refers to ...'
                        m_is = re.search(r'\b(?:The term\s+)?[\'\"‘“]?' + re.escape(word) + r'[\'\"’”]?\s+is\s+(?:an?\s+([a-z]+)\s+that\s+(?:describes|refers\s+to|means)\s+)([^\.\n;]{15,250}\.?)', clean, re.IGNORECASE)
                        if m_is:
                            pos = m_is.group(1).lower()
                            core = m_is.group(2).strip()
                            if not any(re.search(j, core, re.I) for j in junk_pats):
                                fallback_regex_def = f'({pos}) {core[0].upper() + core[1:]}'
                                continue

                        # Match 3: 'X is a device/instrument/...'
                        m_dev = re.search(r'\b' + re.escape(word) + r'\s+is\s+(?:a\s+|an\s+)([^\.\n;]{15,250}\.?)', clean, re.IGNORECASE)
                        if m_dev:
                            core = m_dev.group(1).strip()
                            if not any(re.search(j, core, re.I) for j in junk_pats) and not any(re.search(p, core, re.I) for p in proper_noun_pats):
                                fallback_regex_def = f'(noun) {core[0].upper() + core[1:]}'
                                continue

                        # Match 4: Definition following colon 'X : [A-Z]...'
                        m_col = re.search(r'\b' + re.escape(word) + r'\b\s*:\s*([A-Z][^\.\n]{15,200}\.?)', clean)
                        if m_col:
                            core = m_col.group(1).strip()
                            if not any(re.search(j, core, re.I) for j in junk_pats) and not any(re.search(p, core, re.I) for p in proper_noun_pats):
                                if re.match(r'^(?:The|A|An|One|Of|In|Having|Marked|Characterized|To|Pertaining|Relating)\b', core, re.I):
                                    fallback_regex_def = f'{core}'
                                    continue

                        # Match 5: 'X (noun) The act of ...' or 'X noun: The ...'
                        m_noun = re.search(r'\b' + re.escape(word) + r'\b\s*(?:\([^)]*\)\s*)*(?:\(noun\)|\bnoun\b)\s*[:\-]?\s*([A-Z][^\.\n]{15,200}\.?)', clean, re.IGNORECASE)
                        if m_noun:
                            core = m_noun.group(1).strip()
                            if not any(re.search(j, core, re.I) for j in junk_pats) and not any(re.search(p, core, re.I) for p in proper_noun_pats):
                                if not any(core.lower().startswith(b) for b in ['explore', 'learn', 'see', 'click', 'discover', 'check']):
                                    fallback_regex_def = f'(noun) {core}'
                                    continue

                        # Match 6: Standard snippet from Wiktionary/Vocabulary
                        m_snip = re.search(r'\b' + re.escape(word) + r'\b\s*(?:\([^)]*\)\s*)*([A-Z][^\.\n]{15,200}\.?)', clean)
                        if m_snip:
                            defn = m_snip.group(1).strip()
                            if not any(re.search(j, defn, re.I) for j in junk_pats) and not any(re.search(p, defn, re.I) for p in proper_noun_pats):
                                if not any(defn.lower().startswith(b) for b in ['explore', 'learn', 'see', 'click', 'discover', 'check', 'what', 'how', 'why']):
                                    fallback_regex_def = defn
                                    continue
            except Exception:
                continue
    except Exception:
        pass

    # 4. Use Gemini AI judgment over DDG snippets (or directly) when GEMINI_API_KEY is configured
    if os.environ.get('GEMINI_API_KEY'):
        ai_def = lookup_ai_definition(word_upper, candidate_snippets=ddg_candidates)
        if ai_def:
            return ai_def
        return None

    return fallback_regex_def

def get_word_definitions_for_aw_check(word, allow_online=True):
    w_upper = word.upper().strip()
    if w_upper in _AW_CHECK_DEF_CACHE:
        return _AW_CHECK_DEF_CACHE[w_upper]

    defs = []
    seen = set()

    # 1. Check in-memory definitions cache
    global DEFINITIONS_CACHE
    if not DEFINITIONS_CACHE:
        load_definitions()
    if DEFINITIONS_CACHE and w_upper in DEFINITIONS_CACHE and DEFINITIONS_CACHE[w_upper]:
        d = DEFINITIONS_CACHE[w_upper].strip()
        defs.append(d)
        seen.add(d)

    # 2. Query local database wiktionary_definitions
    try:
        conn = sqlite3.connect(DB_PATH, timeout=1)
        cursor = conn.cursor()
        cursor.execute("SELECT definition FROM wiktionary_definitions WHERE word = ?;", (w_upper,))
        row = cursor.fetchone()
        conn.close()
        if row and row[0]:
            d_raw = row[0].strip()
            if not re.match(r'^(?:\([^)]+\)\s*)?alternative\s+letter-case\s+form\s+of\b', d_raw, re.IGNORECASE):
                if d_raw not in seen:
                    defs.append(d_raw)
                    seen.add(d_raw)
    except Exception as e:
        pass

    # 3. Fetch online Wiktionary definitions when allow_online=True (fast bounded lookup, catches obsolete/archaic tags)
    needs_online = bool(allow_online)
    if needs_online:
        import urllib.request, urllib.parse, json, html
        # Try lowercase first (most common) then title-cased if needed
        candidates = [w_upper.lower()]
        if w_upper.lower() != w_upper.capitalize():
            candidates.append(w_upper.capitalize())
        for term in candidates:
            url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{urllib.parse.quote(term)}"
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'MorphemeBot/1.0 (https://morpheme.games; admin@morpheme.games)'}
            )
            try:
                with urllib.request.urlopen(req, timeout=0.8) as resp:
                    api_data = json.loads(resp.read().decode('utf-8'))
                    if isinstance(api_data, dict) and "en" in api_data:
                        for item in api_data["en"]:
                            pos = item.get("partOfSpeech", "")
                            if pos.lower() == 'proper noun':
                                continue
                            for d in item.get("definitions", []):
                                raw = d.get("definition", "")
                                text = re.sub(r"<[^>]+>", "", raw)
                                text = re.sub(r"\s+", " ", text).strip()
                                text = html.unescape(text)
                                if text:
                                    if _AW_DISALLOWED_PROPER_NOUN_REGEX.search(text):
                                        continue
                                    if text not in seen:
                                        seen.add(text)
                                        defs.append(f"({pos}) {text}" if pos else text)
                        if defs:
                            break
            except Exception:
                pass

        # Check morphological suffix derivation from known dictionary words (e.g. plurals -S/-ES/-IES, conjugations -ED/-ING)
        if (not defs) or all(d.startswith('(Proper noun)') or _AW_DISALLOWED_PROPER_NOUN_REGEX.search(d) for d in defs):
            try:
                morph_def = format_resolved_definition(w_upper)
                if morph_def and not _AW_DISALLOWED_PROPER_NOUN_REGEX.search(morph_def) and morph_def not in seen:
                    defs.append(morph_def)
                    seen.add(morph_def)
            except Exception:
                pass

        # If Wiktionary API & morphology returned no definitions or only proper nouns, search web sources
        if allow_online and ((not defs) or all(d.startswith('(Proper noun)') or _AW_DISALLOWED_PROPER_NOUN_REGEX.search(d) for d in defs)):
            try:
                web_def = lookup_web_search_definition(w_upper)
                if web_def and not _AW_DISALLOWED_PROPER_NOUN_REGEX.search(web_def) and web_def not in seen:
                    defs.append(web_def)
                    seen.add(web_def)
            except Exception:
                pass

        # Cache definitions in memory for the duration of this check
        # (DB insertion is deferred until word is actually accepted in ensure_aw_definitions_for_words)
        if defs:
            try:
                def_str = "; ".join(defs)
                if DEFINITIONS_CACHE is not None and w_upper not in DEFINITIONS_CACHE:
                    DEFINITIONS_CACHE[w_upper] = def_str
            except Exception:
                pass

    _AW_CHECK_DEF_CACHE[w_upper] = defs
    return defs

def check_disallowed_direct_def(defn):
    if not defn:
        return None
    m = _AW_DISALLOWED_MISSPELLED_REGEX.search(defn)
    if m:
        return ('a misspelling', defn)
    m = _AW_DISALLOWED_ABBREV_REGEX.search(defn)
    if m:
        return ('an abbreviation', defn)
    m = _AW_DISALLOWED_OB_REGEX.search(defn)
    if m:
        return ('an obsolete word', defn)
    m = _AW_DISALLOWED_PROPER_NOUN_REGEX.search(defn)
    if m:
        return ('a proper noun', defn)
    return None

def check_word_disallowed_with_reason(word, visited=None, depth=0, allow_online=True):
    if visited is None:
        visited = set()
    w_upper = word.upper().strip()
    if depth == 0 and w_upper in _AW_DISALLOWED_CHECK_CACHE:
        return _AW_DISALLOWED_CHECK_CACHE[w_upper]

    if w_upper in visited or depth > 3:
        return None
    visited.add(w_upper)

    defs = get_word_definitions_for_aw_check(w_upper, allow_online=allow_online)
    
    # 1. Direct check on word's definitions
    for d in defs:
        direct = check_disallowed_direct_def(d)
        if direct:
            reason_type, full_def = direct
            clean_def = re.sub(r'\s+', ' ', full_def).strip()
            if len(clean_def) > 85:
                clean_def = clean_def[:82] + '...'
            res = (True, reason_type, f"'{w_upper}' is {reason_type} ({clean_def})")
            if depth == 0:
                _AW_DISALLOWED_CHECK_CACHE[w_upper] = res
            return res

    # 2. Check pointers inside definitions (e.g. "plural of FOO", "alternative form of BAR")
    for d in defs:
        for m in _AW_POINTER_PATTERN.finditer(d):
            root = m.group(2).upper().strip()
            if root and root != w_upper and root not in visited:
                # If root is already an accepted game word, it is inherently approved
                if word_validator.is_valid_word_authoritative(root) or word_validator.is_added_word(root):
                    continue
                root_res = check_word_disallowed_with_reason(root, visited.copy(), depth + 1, allow_online=False)
                if root_res:
                    _, reason_type, _ = root_res
                    res = (True, reason_type, f"'{w_upper}' derives from {reason_type} ('{root}')")
                    if depth == 0:
                        _AW_DISALLOWED_CHECK_CACHE[w_upper] = res
                    return res

    # 3. Morphological suffix stripping fallback (ONLY if word has no definitions of its own)
    if not defs:
        candidate_roots = []
        if w_upper.endswith('IES') and len(w_upper) > 4:
            candidate_roots.append(w_upper[:-3] + 'Y')
        if w_upper.endswith('ES') and len(w_upper) > 4:
            if (w_upper.endswith('SES') or w_upper.endswith('SHES') or w_upper.endswith('CHES') or w_upper.endswith('XES') or w_upper.endswith('ZES')):
                candidate_roots.append(w_upper[:-2])
            candidate_roots.append(w_upper[:-1]) # e.g. HOSTILISES -> HOSTILISE
        elif w_upper.endswith('S') and not w_upper.endswith('SS') and len(w_upper) > 3:
            candidate_roots.append(w_upper[:-1])
        if w_upper.endswith('ED') and len(w_upper) > 4:
            candidate_roots.append(w_upper[:-2])
            candidate_roots.append(w_upper[:-1])
        if w_upper.endswith('ING') and len(w_upper) > 5:
            candidate_roots.append(w_upper[:-3])
            candidate_roots.append(w_upper[:-3] + 'E')

        for r in candidate_roots:
            if r not in visited:
                # If root is already an accepted authoritative word or in Added Words, it's inherently approved
                if word_validator.is_valid_word_authoritative(r) or word_validator.is_added_word(r):
                    continue
                root_res = check_word_disallowed_with_reason(r, visited.copy(), depth + 1, allow_online=False)
                if root_res:
                    _, reason_type, _ = root_res
                    res = (True, reason_type, f"'{w_upper}' derives from {reason_type} ('{r}')")
                    if depth == 0:
                        _AW_DISALLOWED_CHECK_CACHE[w_upper] = res
                    return res

    if depth == 0:
        _AW_DISALLOWED_CHECK_CACHE[w_upper] = None
    return None

def _is_in_added_words(w):
    w_u = w.strip().upper() if isinstance(w, str) else ''
    if not w_u:
        return False
    if word_validator and word_validator.is_added_word(w_u):
        return True
    if hasattr(word_validator, 'added_words') and w_u in word_validator.added_words:
        return True
    if hasattr(word_validator, 'added_words_list') and w_u in word_validator.added_words_list:
        return True
    global ADDED_WORDS_LIST_CACHE
    if ADDED_WORDS_LIST_CACHE is not None and w_u in ADDED_WORDS_LIST_CACHE:
        return True
    return False

@app.route('/api/mods/added_words/add', methods=['POST'])
@mod_required
def add_added_word_api():
    data = request.json or {}
    raw_word = data.get('word', '')
    if isinstance(raw_word, list):
        words = [w.strip().upper() for w in raw_word if w and w.strip()]
    else:
        words = [w.strip().upper() for w in str(raw_word).replace(',', ' ').split() if w.strip()]
        
    if not words:
        return jsonify({'error': 'Word required'}), 400

    # 1. Check for words already in official dictionaries (CSW/NWL/16plus)
    official_words = [w for w in words if word_validator.is_valid_word_authoritative(w)]
    if official_words and len(words) == 1:
        return jsonify({
            'error': f"'{official_words[0]}' is already a valid word in the official dictionaries (CSW/NWL/16plus).",
            'is_authoritative': True
        }), 400

    # 2. Check for words already in Added Words (AW)
    aw_words = [w for w in words if w not in official_words and _is_in_added_words(w)]
    if aw_words and len(words) == 1:
        return jsonify({
            'error': f"'{aw_words[0]}' is already a valid word in Added Words (AW).",
            'is_added_word': True
        }), 400

    # 3. Filter out words already present in either official dictionaries or Added Words
    valid_to_add = [w for w in words if not word_validator.is_valid_word_authoritative(w) and not _is_in_added_words(w)]
    if not valid_to_add:
        if official_words and not aw_words:
            return jsonify({
                'error': "All specified words are already in the official dictionaries (CSW/NWL/16plus).",
                'is_authoritative': True
            }), 400
        elif aw_words and not official_words:
            return jsonify({
                'error': "All specified words are already in Added Words (AW).",
                'is_added_word': True
            }), 400
        else:
            return jsonify({
                'error': "All specified words are already present in the dictionaries (official dictionaries or Added Words).",
                'is_authoritative': True
            }), 400

    # Strict Validation: do not add word if it is or derives from an obsolete, abbreviation, or misspelling
    disallowed_reasons = []
    accepted_words = []
    for w in valid_to_add:
        rejected = check_word_disallowed_with_reason(w)
        if rejected:
            disallowed_reasons.append(rejected[2])
        else:
            accepted_words.append(w)

    if not accepted_words:
        if len(disallowed_reasons) == 1:
            err_msg = f"{disallowed_reasons[0]} and was not added to Added Words."
        else:
            err_msg = f"Words not added: {'; '.join(disallowed_reasons)}."
        return jsonify({
            'error': err_msg,
            'disallowed': True
        }), 400

    valid_to_add = accepted_words
        
    try:
        # Update in-memory sets instantly (in reverse so words[0] ends up at index 0)
        for w in reversed(valid_to_add):
            word_validator.add_word_in_memory(w)
        
        # Clear local/endpoint caches instantly
        TOOLS_DICT_CACHE.clear()
        LISTS_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        _WORD_DICTS_CACHE.clear()
        _DEF_RESPONSE_CACHE.clear()
        
        # Update ADDED_WORDS_LIST_CACHE in-memory so the list API is instantly updated
        global ADDED_WORDS_LIST_CACHE, LAST_ADDED_WORDS_LIST_MTIME
        ADDED_WORDS_LIST_CACHE = list(word_validator.added_words_list)
        LAST_ADDED_WORDS_LIST_MTIME = time.time() + 3600.0 # Prevent reload until thread finishes

        # Synchronously update Added Words files on disk immediately
        with _added_words_file_lock:
            lines = []
            if os.path.exists(ADDED_WORDS_FILE):
                with open(ADDED_WORDS_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = [line.strip().upper() for line in f if line.strip()]
            for w in valid_to_add:
                while w in lines:
                    lines.remove(w)
            for w in reversed(valid_to_add):
                lines.insert(0, w)

            # 1. Write to added_words.txt
            with open(ADDED_WORDS_FILE, 'w', encoding='utf-8') as f:
                for l in lines:
                    f.write(f"{l}\n")

            # 2. Write to added_words_duplicate.txt
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dup_file = os.path.join(base_dir, 'dictionaries', 'added_words_duplicate.txt')
            with open(dup_file, 'w', encoding='utf-8') as f:
                for l in lines:
                    f.write(f"{l}\n")
            
            # 2.5 Record addition dates in added_words_dates.txt
            try:
                today_str = datetime.datetime.now(ZoneInfo("America/Chicago")).strftime('%d/%m/%Y')
                existing_dates = []
                if os.path.exists(ADDED_WORDS_DATES_FILE):
                    with open(ADDED_WORDS_DATES_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                        existing_dates = [l.strip() for l in f if l.strip() and not l.startswith('#')]
                valid_set = set(valid_to_add)
                filtered_dates = [l for l in existing_dates if l.split('\t')[0].upper() not in valid_set]
                new_date_entries = [f"{w}\t{today_str}" for w in valid_to_add]
                combined_dates = new_date_entries + filtered_dates
                with open(ADDED_WORDS_DATES_FILE, 'w', encoding='utf-8') as f:
                    f.write("# WORD\tDATE\n")
                    for entry in combined_dates:
                        f.write(f"{entry}\n")
            except Exception as e:
                print(f"[Tools] Error updating added_words_dates.txt on add: {e}")
            
            # 3. Sync with Global Tally stats file
            for w in valid_to_add:
                _update_word_stats(w, "add")
            
            curr_mtime = os.path.getmtime(ADDED_WORDS_FILE)
            LAST_ADDED_WORDS_LIST_MTIME = curr_mtime
            LAST_ADDED_WORDS_MTIME = curr_mtime
            if word_validator is not None:
                word_validator._added_words_mtime = curr_mtime

        # Resolve definitions in background so adding words + variants never times out the HTTP request
        threading.Thread(target=ensure_aw_definitions_for_words, args=(list(valid_to_add),), daemon=True).start()

        # Revalidate pre-generated +AW boards in background so stale Spinner Sets are removed
        try:
            from board_generator import revalidate_pregenerated_boards_bg
            revalidate_pregenerated_boards_bg(only_aw=True)
        except Exception as _reval_err:
            print(f"[AddedWords] Error triggering pregenerated board revalidation: {_reval_err}")

        msg = f'New word "{valid_to_add[0]}" added to Added Words list successfully.' if len(valid_to_add) == 1 else f'{len(valid_to_add)} words added to Added Words list successfully.'
        skipped_info = []
        if official_words:
            skipped_info.append(f"already in official dictionaries: {', '.join(official_words)}")
        if aw_words:
            skipped_info.append(f"already in Added Words: {', '.join(aw_words)}")
        if disallowed_reasons:
            skipped_info.append(f"disallowed: {'; '.join(disallowed_reasons)}")
        if skipped_info:
            msg += f" (Note: {'; '.join(skipped_info)})"
        return jsonify({
            'success': True, 
            'message': msg,
            'added_words': valid_to_add,
            'code_version': 'V5-STRICT-UNIQUE'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mods/added_words/remove', methods=['POST'])
def remove_added_word():
    # Only moderators can remove
    username = session.get('username')
    if not is_mod(username):
        return jsonify({'error': 'Unauthorized'}), 401
        
    data = request.json or {}
    raw_word = data.get('word', '')
    if isinstance(raw_word, list):
        words = [w.strip().upper() for w in raw_word if w and w.strip()]
    else:
        # Split by comma or whitespace for rapid bulk removal
        words = [w.strip().upper() for w in str(raw_word).replace(',', ' ').split() if w.strip()]
        
    if not words:
        return jsonify({'error': 'Word is required'}), 400

    present_in_aw = [w for w in words if _is_in_added_words(w)]
    missing_from_aw = [w for w in words if not _is_in_added_words(w)]

    if missing_from_aw and not present_in_aw:
        if len(words) == 1:
            msg = f"The sequence '{words[0]}' is not present in AW."
        else:
            msg = f"The sequences are not present in AW: {', '.join(missing_from_aw)}."
        return jsonify({
            'success': False,
            'error': msg,
            'not_found': True,
            'message': msg,
            'removed_words': [],
            'not_found_words': missing_from_aw
        })
        
    try:
        # Update in-memory sets instantly for words present in AW
        for w in present_in_aw:
            word_validator.remove_word_in_memory(w)
        
        # Clear local/endpoint caches instantly
        TOOLS_DICT_CACHE.clear()
        LISTS_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        _WORD_DICTS_CACHE.clear()
        _DEF_RESPONSE_CACHE.clear()
        
        # Update ADDED_WORDS_LIST_CACHE in-memory so the list API is instantly updated
        global ADDED_WORDS_LIST_CACHE, LAST_ADDED_WORDS_LIST_MTIME, LAST_ADDED_WORDS_MTIME
        ADDED_WORDS_LIST_CACHE = list(word_validator.added_words_list)

        # Synchronously update files on disk immediately
        with _added_words_file_lock:
            lines = []
            if os.path.exists(ADDED_WORDS_FILE):
                with open(ADDED_WORDS_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = [line.strip().upper() for line in f if line.strip()]
            
            remove_set = set(present_in_aw)
            new_lines = [l for l in lines if l not in remove_set]
            
            # 1. Write to added_words.txt
            with open(ADDED_WORDS_FILE, 'w', encoding='utf-8') as f:
                for l in new_lines:
                    f.write(l + '\n')
                    
            # 2. Write to added_words_duplicate.txt
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dup_file = os.path.join(base_dir, 'dictionaries', 'added_words_duplicate.txt')
            with open(dup_file, 'w', encoding='utf-8') as f:
                for l in new_lines:
                    f.write(l + '\n')
            
            # 2.5 Remove from added_words_dates.txt
            if os.path.exists(ADDED_WORDS_DATES_FILE):
                try:
                    with open(ADDED_WORDS_DATES_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                        date_lines = [l.strip() for l in f if l.strip()]
                    kept_dates = [l for l in date_lines if l.startswith('#') or l.split('\t')[0].upper() not in remove_set]
                    with open(ADDED_WORDS_DATES_FILE, 'w', encoding='utf-8') as f:
                        for entry in kept_dates:
                            f.write(f"{entry}\n")
                except Exception as e:
                    print(f"[Tools] Error removing from added_words_dates.txt: {e}")
            
            # 3. Sync with Global Tally
            for w in present_in_aw:
                _update_word_stats(w, "remove")
            
            curr_mtime = os.path.getmtime(ADDED_WORDS_FILE)
            LAST_ADDED_WORDS_LIST_MTIME = curr_mtime
            LAST_ADDED_WORDS_MTIME = curr_mtime
            if word_validator is not None:
                word_validator._added_words_mtime = curr_mtime

        msg = f'Word "{present_in_aw[0]}" removed from Added Words list successfully.' if len(present_in_aw) == 1 else f'{len(present_in_aw)} words removed from Added Words list successfully.'
        if missing_from_aw:
            if len(missing_from_aw) == 1:
                msg += f" (Note: The sequence '{missing_from_aw[0]}' is not present in AW.)"
            else:
                msg += f" (Note: The sequences {', '.join(missing_from_aw)} are not present in AW.)"
        return jsonify({'success': True, 'message': msg, 'removed_words': present_in_aw, 'not_found': missing_from_aw})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mods/dictionary/submit', methods=['POST'])
def submit_dictionary_words():
    """
    User Request: When uploading any list, ensure that the word currently being worked on
    is not already present in the respective dictionary list (NWL or CSW).
    If it is already present, move on to the next word (skip it).
    If the word is not present in NWL or CSW already, then add the word.
    Also remove newly added words from Added Words (promoted).
    """
    username = session.get('username')
    if not is_mod(username):
        return jsonify({'error': 'Unauthorized'}), 401

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'}), 400
    
    filename = file.filename
    if filename not in ['newNWL.txt', 'newCSW.txt']:
        return jsonify({'success': False, 'error': 'Invalid file name. Must be newNWL.txt or newCSW.txt'}), 400

    try:
        content = file.read().decode('utf-8', errors='ignore')
        raw_words = [line.strip().upper() for line in content.splitlines() if line.strip() and not line.strip().startswith('#')]
        
        # Deduplicate while preserving order
        seen_input = set()
        input_words = []
        for w in raw_words:
            w_clean = re.sub(r'[^A-Z]', '', w)
            if w_clean and w_clean not in seen_input:
                seen_input.add(w_clean)
                input_words.append(w_clean)

        if not input_words:
            return jsonify({'success': False, 'error': 'File contains no valid words'}), 400

        base_dir = os.path.dirname(__file__)
        dict_dir = os.path.join(base_dir, 'dictionaries')
        is_nwl = (filename == 'newNWL.txt')
        target_dict_label = 'NWL' if is_nwl else 'CSW'
        custom_file_name = 'custom_nwl.txt' if is_nwl else 'custom_csw.txt'
        custom_path = os.path.join(dict_dir, custom_file_name)
        
        # 1. Load full existing dictionary words to check against
        existing_dict_words = set()
        base_dict_file = os.path.join(dict_dir, 'NWL.txt' if is_nwl else 'CSW.txt')
        if os.path.exists(base_dict_file):
            with open(base_dict_file, 'r', encoding='utf-8', errors='ignore') as f:
                existing_dict_words.update(line.strip().upper() for line in f if line.strip())
        if os.path.exists(custom_path):
            with open(custom_path, 'r', encoding='utf-8', errors='ignore') as f:
                existing_dict_words.update(line.strip().upper() for line in f if line.strip())

        # Word-by-word checking:
        to_add = []
        skipped = []
        for w in input_words:
            if w in existing_dict_words:
                skipped.append(w)
            else:
                to_add.append(w)
                existing_dict_words.add(w)

        # 2. Add non-present words to custom dictionary file alphabetically
        if to_add:
            curr_custom = set()
            if os.path.exists(custom_path):
                with open(custom_path, 'r', encoding='utf-8', errors='ignore') as f:
                    curr_custom = {line.strip().upper() for line in f if line.strip()}
            curr_custom.update(to_add)
            with open(custom_path, 'w', encoding='utf-8') as f:
                for w in sorted(curr_custom):
                    f.write(w + '\n')

            # 3. Tracking Table: "new_NWL.txt" or "new_CSW.txt"
            tracking_filename = 'new_NWL.txt' if is_nwl else 'new_CSW.txt'
            tracking_path = os.path.join(dict_dir, tracking_filename)
            tracked_words = set()
            if os.path.exists(tracking_path):
                with open(tracking_path, 'r', encoding='utf-8', errors='ignore') as f:
                    tracked_words = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}

            new_to_track = [w for w in sorted(to_add) if w not in tracked_words]
            today_str = datetime.datetime.now(ZoneInfo("America/Chicago")).strftime('%d/%m/%Y')
            with open(tracking_path, 'a', encoding='utf-8') as f:
                for w in new_to_track:
                    f.write(f"{w}\t{today_str}\n")

            # 4. Remove from Added Words (Staging Area: added_words.txt, added_words_duplicate.txt, added_words_dates.txt)
            to_add_set = set(to_add)
            for aw_file in [ADDED_WORDS_FILE, os.path.join(dict_dir, 'added_words_duplicate.txt')]:
                if os.path.exists(aw_file):
                    try:
                        with open(aw_file, 'r', encoding='utf-8', errors='ignore') as f:
                            lines = [l.strip().upper() for l in f if l.strip()]
                        kept = [l for l in lines if l not in to_add_set]
                        with open(aw_file, 'w', encoding='utf-8') as f:
                            for w in kept:
                                f.write(w + '\n')
                    except Exception as e:
                        print(f"[Admin] Error updating {aw_file}: {e}")

            if os.path.exists(ADDED_WORDS_DATES_FILE):
                try:
                    with open(ADDED_WORDS_DATES_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                        date_lines = [l.strip() for l in f if l.strip()]
                    kept_dates = [l for l in date_lines if l.startswith('#') or l.split('\t')[0].upper() not in to_add_set]
                    with open(ADDED_WORDS_DATES_FILE, 'w', encoding='utf-8') as f:
                        for entry in kept_dates:
                            f.write(f"{entry}\n")
                except Exception as e:
                    print(f"[Admin] Error removing from added_words_dates.txt on promotion: {e}")

            # 5. Initialize counts in word_stats.json for the new words
            for w in to_add:
                _update_word_stats(w, "add")

            # Trigger dynamic definitions processing in background
            ensure_definitions_background(list(to_add))

        # 6. Reload Word Validator & Caches
        if word_validator:
            word_validator._load_dictionaries()

        global LISTS_CACHE, TOOLS_DICT_CACHE, COMBO_QUERY_CACHE, _WORD_DICTS_CACHE
        LISTS_CACHE.clear()
        TOOLS_DICT_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        _WORD_DICTS_CACHE.clear()

        if to_add:
            try:
                from board_generator import revalidate_pregenerated_boards_bg
                revalidate_pregenerated_boards_bg(only_aw=False)
            except Exception as _reval_err:
                print(f"[Admin] Error triggering pregenerated board revalidation: {_reval_err}")

        return jsonify({
            'success': True,
            'added_count': len(to_add),
            'skipped_count': len(skipped),
            'total_processed': len(input_words),
            'target': target_dict_label,
            'message': f"Processed {len(input_words)} words: {len(to_add)} added to {target_dict_label}, {len(skipped)} already in dictionary (skipped)."
        })

    except Exception as e:
        print(f"[Admin] Dictionary upload error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

_DEFS_FILE_LOCK = threading.Lock()

@app.route('/api/mods/definitions/add', methods=['POST'])
@login_required
def add_definition_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json
    word_input = data.get('word', '').strip()
    pronunciation = data.get('pronunciation', '').strip().upper()
    definition = data.get('definition', '').strip()
    
    if not word_input or not definition:
        return jsonify({'error': 'Word and definition required'}), 400
        
    # Split by comma to support multiple words
    words = [w.strip().upper() for w in word_input.split(',')]
    words = [w for w in words if w]
    
    if not words:
        return jsonify({'error': 'Word and definition required'}), 400
        
    global DEFINITIONS_PATH, DEFINITIONS_CACHE, _UNDEFINED_WORDS_CACHE
    if not DEFINITIONS_PATH:
        DEFINITIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'Definitions.txt')
    if not DEFINITIONS_CACHE:
        load_definitions()
        
    try:
        # Ensure definitions directory exists
        os.makedirs(os.path.dirname(DEFINITIONS_PATH), exist_ok=True)
                
        # Store in cache temporarily so format_resolved_definition can look up references
        for word in words:
            DEFINITIONS_CACHE[word] = definition
            
        resolved_defs = {}
        for word in words:
            formatted_def = format_resolved_definition(word)
            final_def = formatted_def or definition
            DEFINITIONS_CACHE[word] = final_def
            resolved_defs[word] = final_def
        
        # Separate Added Words from Official Words
        aw_pairs = []
        csw_pairs = []
        for word, final_def in resolved_defs.items():
            if word_validator and word in word_validator.added_words:
                aw_pairs.append((word, final_def))
            else:
                csw_pairs.append((word, final_def))

        if aw_pairs:
            save_aw_definitions_batch(aw_pairs)

        if csw_pairs:
            with _DEFS_FILE_LOCK:
                with open(DEFINITIONS_PATH, 'a', encoding='utf-8') as f:
                    for word, final_def in csw_pairs:
                        f.write(f"{word} - {final_def}\n")
        
        # Fast in-memory update to undefined words cache (milliseconds vs 5+ seconds)
        with _UNDEFINED_WORDS_LOCK:
            if _UNDEFINED_WORDS_CACHE and isinstance(_UNDEFINED_WORDS_CACHE.get('words'), list):
                words_set = set(words)
                _UNDEFINED_WORDS_CACHE['words'] = [w for w in _UNDEFINED_WORDS_CACHE['words'] if w not in words_set]
                if '_debug' in _UNDEFINED_WORDS_CACHE:
                    _UNDEFINED_WORDS_CACHE['_debug']['defined_count'] = len(DEFINITIONS_CACHE)
                    _UNDEFINED_WORDS_CACHE['_debug']['undefined_count'] = len(_UNDEFINED_WORDS_CACHE['words'])
        
        if pronunciation:
            pron_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'pronunciations.txt')
            global PRONUNCIATIONS_CACHE, _UNPRONOUNCED_WORDS_CACHE
            if PRONUNCIATIONS_CACHE is None:
                load_pronunciations()
            try:
                with open(pron_path, 'a', encoding='utf-8') as f_pron:
                    for w in words:
                        PRONUNCIATIONS_CACHE[w] = pronunciation
                        f_pron.write(f"{w} - {pronunciation}\n")
                _UNPRONOUNCED_WORDS_CACHE = None
            except Exception as e_pron:
                print(f"Error saving pronunciation: {e_pron}")

        if len(words) > 1:
            msg = f"Definitions for {', '.join(words)} set."
        else:
            msg = f"Definition for {words[0]} set."
            
        return jsonify({'success': True, 'message': msg, 'words': words})
    except Exception as e:
        print(f"Error updating definitions: {e}")
        return jsonify({'error': str(e)}), 500

_UNDEFINED_WORDS_CACHE = None
_UNDEFINED_WORDS_LOCK = threading.Lock()

def compute_undefined_words(force=False):
    global _UNDEFINED_WORDS_CACHE
    with _UNDEFINED_WORDS_LOCK:
        if not force and _UNDEFINED_WORDS_CACHE is not None:
            return _UNDEFINED_WORDS_CACHE
            
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dicts_dir = os.path.join(base_dir, 'dictionaries')

            # Definitions from DEFINITIONS_CACHE (or disk)
            global DEFINITIONS_CACHE
            if not DEFINITIONS_CACHE:
                load_definitions()
            defined_words = set(DEFINITIONS_CACHE.keys()) if DEFINITIONS_CACHE else set()

            # Also load from wiktionary_definitions DB table
            try:
                conn = sqlite3.connect(DB_PATH, timeout=10)
                cursor = conn.cursor()
                cursor.execute("SELECT word FROM wiktionary_definitions;")
                for row in cursor.fetchall():
                    defined_words.add(row[0].strip().upper())
                conn.close()
            except Exception as db_err:
                print(f"[Definition Management] Could not read wiktionary_definitions: {db_err}")

            def _read_wordlist(path):
                words = set()
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
                        for ln in fh:
                            ln = ln.strip()
                            if ln and not ln.startswith('#'):
                                words.add(ln.split()[0].upper())
                return words

            nwl_words   = _read_wordlist(os.path.join(dicts_dir, 'NWL.txt'))
            csw_words   = _read_wordlist(os.path.join(dicts_dir, 'CSW.txt'))
            long_words  = _read_wordlist(os.path.join(dicts_dir, '16plus.txt'))
            added_words = _read_wordlist(os.path.join(dicts_dir, 'added_words.txt'))
            new_nwl     = _read_wordlist(os.path.join(dicts_dir, 'new_NWL.txt'))
            new_csw     = _read_wordlist(os.path.join(dicts_dir, 'new_CSW.txt'))

            all_vocab = nwl_words | csw_words | long_words | added_words | new_nwl | new_csw

            # All words without a definition, sorted by length (shortest first) then alphabetically
            undefined_words = [w for w in all_vocab if w not in defined_words]
            undefined_words.sort(key=lambda x: (len(x), x))

            _UNDEFINED_WORDS_CACHE = {
                'success': True,
                'words': undefined_words,
                '_debug': {
                    'total_vocab_count': len(all_vocab),
                    'defined_count': len(defined_words),
                    'undefined_count': len(undefined_words),
                }
            }
            return _UNDEFINED_WORDS_CACHE
        except Exception as e:
            print(f"Error computing undefined words: {e}")
            return {'success': False, 'error': str(e), 'words': []}

@app.route('/api/mods/definitions/undefined', methods=['GET'])
@login_required
def get_undefined_words_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
        
    force = request.args.get('force', 'false').lower() == 'true'
    result = compute_undefined_words(force=force)
    status_code = 200 if result.get('success') else 500
    return jsonify(result), status_code

_UNPRONOUNCED_WORDS_CACHE = None
_UNPRONOUNCED_WORDS_LOCK = threading.Lock()

def compute_unpronounced_words(force=False):
    global _UNPRONOUNCED_WORDS_CACHE, PRONUNCIATIONS_CACHE
    with _UNPRONOUNCED_WORDS_LOCK:
        if not force and _UNPRONOUNCED_WORDS_CACHE is not None:
            return _UNPRONOUNCED_WORDS_CACHE
            
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            dicts_dir = os.path.join(base_dir, 'dictionaries')

            if PRONUNCIATIONS_CACHE is None:
                load_pronunciations()
            pronounced_words = set(PRONUNCIATIONS_CACHE.keys()) if PRONUNCIATIONS_CACHE else set()

            def _read_wordlist(path):
                words = set()
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
                        for ln in fh:
                            ln = ln.strip()
                            if ln and not ln.startswith('#'):
                                words.add(ln.split()[0].upper())
                return words

            nwl_words   = _read_wordlist(os.path.join(dicts_dir, 'NWL.txt'))
            csw_words   = _read_wordlist(os.path.join(dicts_dir, 'CSW.txt'))
            long_words  = _read_wordlist(os.path.join(dicts_dir, '16plus.txt'))
            added_words = _read_wordlist(os.path.join(dicts_dir, 'added_words.txt'))
            new_nwl     = _read_wordlist(os.path.join(dicts_dir, 'new_NWL.txt'))
            new_csw     = _read_wordlist(os.path.join(dicts_dir, 'new_CSW.txt'))

            all_vocab = nwl_words | csw_words | long_words | added_words | new_nwl | new_csw

            # All words without a pronunciation, sorted by length (shortest first) then alphabetically
            unpronounced_words = [w for w in all_vocab if w not in pronounced_words]
            unpronounced_words.sort(key=lambda x: (len(x), x))

            _UNPRONOUNCED_WORDS_CACHE = {
                'success': True,
                'words': unpronounced_words,
                '_debug': {
                    'total_vocab_count': len(all_vocab),
                    'pronounced_count': len(pronounced_words),
                    'unpronounced_count': len(unpronounced_words),
                }
            }
            return _UNPRONOUNCED_WORDS_CACHE
        except Exception as e:
            print(f"Error computing unpronounced words: {e}")
            return {'success': False, 'error': str(e), 'words': []}

@app.route('/api/mods/pronunciations/unpronounced', methods=['GET'])
@login_required
def get_unpronounced_words_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
        
    force = request.args.get('force', 'false').lower() == 'true'
    result = compute_unpronounced_words(force=force)
    status_code = 200 if result.get('success') else 500
    return jsonify(result), status_code

@app.route('/api/mods/definitions/remove', methods=['POST'])
@login_required
def remove_definition_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json
    word_input = data.get('word', '').strip()
    if not word_input:
        return jsonify({'error': 'Word required'}), 400
        
    # Split by comma to support multiple words
    words = [w.strip().upper() for w in word_input.split(',')]
    words = [w for w in words if w]
    
    if not words:
        return jsonify({'error': 'Word required'}), 400
        
    global DEFINITIONS_PATH, DEFINITIONS_CACHE, _UNDEFINED_WORDS_CACHE
    if not DEFINITIONS_PATH:
        DEFINITIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'Definitions.txt')
    if not DEFINITIONS_CACHE:
        load_definitions()
        
    try:
        removed_words = []
        for w in words:
            if w in DEFINITIONS_CACHE:
                removed_words.append(w)
                DEFINITIONS_CACHE.pop(w, None)

        if not removed_words:
            return jsonify({'error': 'None of the specified words had definitions.'}), 404

        # Remove from wiktionary_definitions DB table if present
        try:
            conn = sqlite3.connect(DB_PATH, timeout=5)
            with conn:
                conn.executemany("DELETE FROM wiktionary_definitions WHERE word = ?;", [(w,) for w in removed_words])
            conn.close()
        except Exception as db_err:
            print(f"[Definitions] Error deleting from wiktionary_definitions: {db_err}")

        # Fast in-memory update to undefined words cache
        with _UNDEFINED_WORDS_LOCK:
            if _UNDEFINED_WORDS_CACHE and isinstance(_UNDEFINED_WORDS_CACHE.get('words'), list):
                _UNDEFINED_WORDS_CACHE['words'].extend(removed_words)
                _UNDEFINED_WORDS_CACHE['words'].sort(key=lambda x: (len(x), x))
                if '_debug' in _UNDEFINED_WORDS_CACHE:
                    _UNDEFINED_WORDS_CACHE['_debug']['defined_count'] = len(DEFINITIONS_CACHE)
                    _UNDEFINED_WORDS_CACHE['_debug']['undefined_count'] = len(_UNDEFINED_WORDS_CACHE['words'])

        # Save to disk in background thread so HTTP response returns immediately (< 5ms)
        def _save_defs_after_removal():
            time.sleep(0.05)
            with _DEFS_FILE_LOCK:
                try:
                    temp_path = DEFINITIONS_PATH + '.tmp'
                    with open(temp_path, 'w', encoding='utf-8') as f:
                        for k, v in sorted(DEFINITIONS_CACHE.items(), key=lambda x: x[0]):
                            f.write(f"{k} - {v}\n")
                    os.replace(temp_path, DEFINITIONS_PATH)
                except Exception as err:
                    print(f"Error asynchronously saving Definitions.txt after removal: {err}")

        threading.Thread(target=_save_defs_after_removal, daemon=True).start()

        if len(removed_words) > 1:
            msg = f"Definitions for {', '.join(removed_words)} removed."
        else:
            msg = f"Definition for {removed_words[0]} removed."
            
        return jsonify({'success': True, 'message': msg, 'words': removed_words})
    except Exception as e:
        print(f"Error removing definition: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/mods/ban_user', methods=['POST'])
@login_required
def ban_user_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json or {}
    username = (data.get('username') or '').strip()
    custom_reason = (data.get('reason') or '').strip()
    ban_reason = custom_reason if custom_reason else f"Permanent ban: Violation of community rules"
    
    if not username:
        return jsonify({'error': 'Username required'}), 400
        
    if username.lower() in ('jeffbabiak', 'jeffb', 'system'):
        return jsonify({'error': 'Cannot ban protected administrator'}), 403

    # Only jeffb can ban another moderator
    caller = session.get('username', '').strip().lower()
    if username.lower() in get_moderators() and caller not in ('jeffb', 'jeffbabiak', 'system'):
        return jsonify({'error': 'Only jeffb can ban another moderator'}), 403

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Get user ID and recorded IP addresses before deletion
        cursor = conn.execute("SELECT id, username, registration_ip, last_ip FROM users WHERE username = ? COLLATE NOCASE", (username,))
        row = cursor.fetchone()
        if not row:
            return jsonify({'error': 'User not found'}), 404
        user_id = row['id']
        actual_username = row['username'] or username
        reg_ip = (row['registration_ip'] or '').strip()
        last_ip = (row['last_ip'] or '').strip()
        
        # Start transaction
        conn.execute("BEGIN TRANSACTION")
        
        # 1. IP Ban: Automatically ban all associated IP addresses
        now_str = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        banned_by = session.get('username', 'Moderator')
        ips_to_ban = {ip for ip in (reg_ip, last_ip) if ip}
        if not ips_to_ban:
            conn.execute("""
                INSERT OR REPLACE INTO ip_bans (ip_address, banned_username, banned_by, reason, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, ('', username, banned_by, ban_reason, now_str))
        else:
            for ip in ips_to_ban:
                conn.execute("""
                    INSERT OR REPLACE INTO ip_bans (ip_address, banned_username, banned_by, reason, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (ip, username, banned_by, ban_reason, now_str))
        
        # 2. Deletions (Erase all user traces)
        # ID-based deletions
        conn.execute("DELETE FROM forum_comments WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM forum_posts WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM forum_reactions WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM forum_thread_bookmarks WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM friends WHERE user_id = ? OR friend_id = ?", (user_id, user_id))
        conn.execute("DELETE FROM match_invites WHERE sender_id = ?", (user_id,))
        conn.execute("DELETE FROM private_match_players WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM private_match_starts WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM private_match_turns WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM private_matches WHERE creator_id = ?", (user_id,))
        conn.execute("DELETE FROM private_messages WHERE sender_id = ? OR receiver_id = ?", (user_id, user_id))
        conn.execute("DELETE FROM round_history WHERE user_id = ?", (user_id,))
        tournament_manager.handle_user_banned(user_id, conn=conn)
        conn.execute("DELETE FROM user_ratings WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM user_settings WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM user_word_tallies WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM word_finds WHERE user_id = ?", (user_id,))
        
        # Name-based string deletions
        conn.execute("DELETE FROM match_invites WHERE recipient_username = ? COLLATE NOCASE", (username,))
        conn.execute("DELETE FROM private_match_players WHERE username = ? COLLATE NOCASE", (username,))
        conn.execute("DELETE FROM private_messages WHERE sender_username = ? COLLATE NOCASE", (username,))
        conn.execute("DELETE FROM moderators WHERE username = ? COLLATE NOCASE", (username,))

        # Finally, delete the user record
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        
        conn.commit()
        
        # If banned user was a moderator, purge from mods file and cache
        remove_moderator(username)
        
        # Reload cache
        reload_banned_ips()

        # 3. Active Memory Eviction: Force-remove banned user from all active rooms in memory
        try:
            from game_room import room_manager
            if room_manager and hasattr(room_manager, 'rooms'):
                for r_id, room in list(room_manager.rooms.items()):
                    is_in_room = False
                    for p in list(getattr(room, 'players', [])):
                        if getattr(p, 'user_id', None) == user_id or str(getattr(p, 'username', '')).lower() == username.lower():
                            is_in_room = True
                            break
                    if not is_in_room:
                        for s in list(getattr(room, 'spectators', [])):
                            if getattr(s, 'user_id', None) == user_id or str(getattr(s, 'username', '')).lower() == username.lower():
                                is_in_room = True
                                break
                    if is_in_room:
                        # Broadcast notice to everyone in the game room in the chatbox
                        room.add_chat_message("System", f"{actual_username} has been banned from all rooms.", is_system=True)
                        room.remove_player(user_id, force=True)
                        room.players = [p for p in room.players if getattr(p, 'user_id', None) != user_id and str(getattr(p, 'username', '')).lower() != username.lower()]
                        room.spectators = [s for s in room.spectators if getattr(s, 'user_id', None) != user_id and str(getattr(s, 'username', '')).lower() != username.lower()]
                        if not hasattr(room, 'evicted_users'):
                            room.evicted_users = {}
                        room.evicted_users[str(user_id)] = f'Banned: {ban_reason}'
                        room.evicted_users[username.lower()] = f'Banned: {ban_reason}'
                        if not hasattr(room, 'left_users'):
                            room.left_users = {}
                        room.left_users[str(user_id)] = time.time()
                        room.left_users[username.lower()] = time.time()
                        print(f"[ban_user_api] Force-evicted banned user {actual_username} (ID: {user_id}) from room {r_id} and posted chat notice")
            cleanup_user_rooms_entirely(user_id)
        except Exception as evict_ex:
            print(f"[ban_user_api] Error evicting user from rooms: {evict_ex}")

        # Recompute global word stats strictly from remaining non-banned users
        try:
            import tally_divisions as td
            td.rebuild_word_stats_from_db(db_path=DB_PATH)
        except Exception as sync_err:
            print(f"[ban_user_api] Error syncing word stats: {sync_err}")

        # Clear Find Count in-memory cache
        global _WORD_FINDS_CACHE
        if isinstance(_WORD_FINDS_CACHE, dict):
            _WORD_FINDS_CACHE.clear()
    except Exception as e:
        conn.rollback()
        print(f"Error banning user: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()
        
    ip_msg = f" (and {len(ips_to_ban)} IP address{'es' if len(ips_to_ban) != 1 else ''})" if ips_to_ban else ""
    return jsonify({'success': True, 'message': f'User {username}{ip_msg} successfully banned and all traces erased.'})


@app.route('/api/mods/ip_bans', methods=['GET'])
@login_required
def get_ip_bans_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    try:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT id, ip_address, banned_username, banned_by, reason, created_at FROM ip_bans ORDER BY id DESC").fetchall()
        bans = [dict(r) for r in rows]
        conn.close()
        return jsonify({'success': True, 'bans': bans})
    except Exception as e:
        print(f"Error fetching IP bans: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/mods/ban_ip', methods=['POST'])
@login_required
def ban_ip_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    data = request.json or {}
    ip = (data.get('ip_address') or '').strip()
    reason = (data.get('reason') or 'Moderator manual IP ban').strip()
    username = (data.get('username') or '').strip()
    
    if username and username.lower() in ('jeffbabiak', 'jeffb', 'system'):
        return jsonify({'error': 'Cannot ban IP associated with protected administrator'}), 403

    if not ip:
        return jsonify({'error': 'IP address is required'}), 400
        
    import ipaddress
    try:
        ipaddress.ip_address(ip)
    except ValueError:
        return jsonify({'error': 'Invalid IPv4 or IPv6 address format'}), 400
        
    banned_by = session.get('username', 'Moderator')
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    
    try:
        with get_db() as conn:
            # Prevent banning any IP currently used by protected accounts
            admin_ips = set()
            rows = conn.execute("SELECT registration_ip, last_ip FROM users WHERE LOWER(username) IN ('jeffbabiak', 'jeffb', 'system')").fetchall()
            for r in rows:
                if r['registration_ip']:
                    admin_ips.add(r['registration_ip'].strip())
                if r['last_ip']:
                    admin_ips.add(r['last_ip'].strip())
            if ip in admin_ips:
                return jsonify({'error': 'Cannot ban IP address associated with protected administrator'}), 403

            conn.execute("""
                INSERT OR REPLACE INTO ip_bans (ip_address, banned_username, banned_by, reason, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (ip, username, banned_by, reason, now_str))
            conn.commit()
            
        reload_banned_ips()

        # Active Memory Eviction: if banned user or matching IP was in an active room, post notice & evict
        try:
            from game_room import room_manager
            if room_manager and hasattr(room_manager, 'rooms'):
                for r_id, room in list(room_manager.rooms.items()):
                    for p in list(getattr(room, 'players', [])):
                        p_name = getattr(p, 'username', '')
                        p_uid = getattr(p, 'user_id', None)
                        p_ip = getattr(p, 'ip', None) or getattr(p, 'client_ip', None)
                        if (username and str(p_name).lower() == username.lower()) or (p_ip and p_ip == ip):
                            room.add_chat_message("System", f"{p_name or username} has been banned from all rooms.", is_system=True)
                            if p_uid:
                                room.remove_player(p_uid, force=True)
                                cleanup_user_rooms_entirely(p_uid)
                            room.players = [pl for pl in room.players if pl is not p]
        except Exception as ip_evict_ex:
            print(f"[ban_ip_api] Error evicting user: {ip_evict_ex}")

        return jsonify({'success': True, 'message': f'IP address {ip} has been banned.'})
    except Exception as e:
        print(f"Error banning IP: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/mods/lift_ip_ban', methods=['POST'])
@login_required
def lift_ip_ban_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({'error': 'Bans are permanent and cannot be lifted.'}), 403


def format_duration_string(minutes):
    """Formats minute count into human-readable duration (e.g. '10 minutes', '1 hour 20 minutes')"""
    if minutes < 60:
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    hours = minutes // 60
    rem_mins = minutes % 60
    h_str = f"{hours} hour" if hours == 1 else f"{hours} hours"
    if rem_mins == 0:
        return h_str
    m_str = f"{rem_mins} minute" if rem_mins == 1 else f"{rem_mins} minutes"
    return f"{h_str} {m_str}"


def parse_timeout_datetime(dt_str):
    """Safely parses timeout timestamp strings or epoch floats into UTC datetime objects."""
    if not dt_str:
        return None
    try:
        ts = float(dt_str)
        return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    except (ValueError, TypeError):
        pass
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%dT%H:%M:%S.%f'):
        try:
            dt = datetime.datetime.strptime(str(dt_str).replace('Z', '').split('+')[0].strip(), fmt)
            return dt.replace(tzinfo=datetime.timezone.utc)
        except Exception:
            pass
    try:
        dt = datetime.datetime.fromisoformat(str(dt_str).replace(' ', 'T').replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt
    except Exception:
        pass
    return None


IP_TIMEOUTS_CACHE = {} # ip -> (timeout_until_dt, offense_count, reason)

def reload_ip_timeouts():
    """Reloads active temporary IP timeouts from database into in-memory structure."""
    global IP_TIMEOUTS_CACHE
    try:
        conn = get_db_connection(DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        rows = conn.execute("SELECT ip_address, timeout_until, timeout_offense_count, timeout_reason FROM ip_timeouts").fetchall()
        new_cache = {}
        for r in rows:
            ip = (r['ip_address'] or '').strip()
            if ip and r['timeout_until']:
                dt = parse_timeout_datetime(r['timeout_until'])
                if dt and dt > now_utc:
                    new_cache[ip] = (dt, r['timeout_offense_count'] or 1, r['timeout_reason'] or 'Temporary restriction')
        IP_TIMEOUTS_CACHE = new_cache
        conn.close()
        print(f"[IP_TIMEOUTS] Loaded {len(IP_TIMEOUTS_CACHE)} active IP timeout(s) into cache.")
    except Exception as e:
        print(f"[IP_TIMEOUTS] Error reloading IP timeouts: {e}")


def check_user_timeout(user_id_or_name, client_ip=None):
    """
    Checks if a user or client IP is currently under timeout.
    Returns (is_timed_out, remaining_seconds, remaining_str, timeout_until_str, offense_count, timeout_reason)
    """
    if client_ip is None and has_request_context():
        try:
            client_ip = get_client_ip()
        except Exception:
            client_ip = None

    if not user_id_or_name and not client_ip:
        return False, 0, "", None, 0, None

    now_utc = datetime.datetime.now(datetime.timezone.utc)

    # 1. Check in-memory IP timeouts cache first
    if client_ip and client_ip in IP_TIMEOUTS_CACHE:
        dt_until, off_count, reason_val = IP_TIMEOUTS_CACHE[client_ip]
        diff_sec = (dt_until - now_utc).total_seconds()
        if diff_sec > 0:
            mins = max(1, int(math.ceil(diff_sec / 60.0)))
            rem_str = format_duration_string(mins)
            return True, diff_sec, rem_str, dt_until.strftime('%Y-%m-%d %H:%M:%S'), off_count, reason_val
        else:
            IP_TIMEOUTS_CACHE.pop(client_ip, None)

    # 2. Check DB
    try:
        conn = get_db_connection(DB_PATH, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            row = None
            if user_id_or_name:
                if str(user_id_or_name).isdigit():
                    row = conn.execute(
                        "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at, timeout_reason FROM users WHERE id = ? OR username = ? COLLATE NOCASE",
                        (int(user_id_or_name), str(user_id_or_name))
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at, timeout_reason FROM users WHERE username = ? COLLATE NOCASE",
                        (str(user_id_or_name),)
                    ).fetchone()

            if row and row['timeout_until']:
                timeout_until_str = row['timeout_until']
                dt_until = parse_timeout_datetime(timeout_until_str)
                if dt_until:
                    diff_sec = (dt_until - now_utc).total_seconds()
                    if diff_sec > 0:
                        mins = max(1, int(math.ceil(diff_sec / 60.0)))
                        rem_str = format_duration_string(mins)
                        reason_val = row['timeout_reason'] or 'Temporary restriction'
                        return True, diff_sec, rem_str, timeout_until_str, (row['timeout_offense_count'] or 0), reason_val

            # Also check ip_timeouts table if client_ip was passed
            if client_ip:
                ip_row = conn.execute("SELECT timeout_until, timeout_offense_count, timeout_reason FROM ip_timeouts WHERE ip_address = ?", (client_ip,)).fetchone()
                if ip_row and ip_row['timeout_until']:
                    dt_until = parse_timeout_datetime(ip_row['timeout_until'])
                    if dt_until:
                        diff_sec = (dt_until - now_utc).total_seconds()
                        if diff_sec > 0:
                            mins = max(1, int(math.ceil(diff_sec / 60.0)))
                            rem_str = format_duration_string(mins)
                            reason_val = ip_row['timeout_reason'] or 'Temporary restriction'
                            IP_TIMEOUTS_CACHE[client_ip] = (dt_until, ip_row['timeout_offense_count'] or 1, reason_val)
                            return True, diff_sec, rem_str, ip_row['timeout_until'], (ip_row['timeout_offense_count'] or 0), reason_val
        finally:
            conn.close()
    except Exception as e:
        print(f"[check_user_timeout] DB error: {e}")
    return False, 0, "", None, 0, None


def apply_automated_penalty(user_id_or_name, username=None, client_ip=None, reason="Violation of community rules", conn=None):
    """
    Applies an automated escalating penalty (10m * 2^(offenses-1)) with 24-hour decay.
    Updates users table, records IP timeout, and evicts from active rooms.
    """
    check_name = str(username or user_id_or_name or '').strip().lower()
    if check_name in ('jeffb', 'jeffbabiak', 'jeffjeff'):
        return None

    if client_ip is None and has_request_context():
        try:
            client_ip = get_client_ip()
        except Exception:
            client_ip = None

    close_conn = False
    if conn is None:
        conn = get_db_connection(DB_PATH, timeout=30.0)
        close_conn = True
    conn.row_factory = sqlite3.Row

    try:
        user_row = None
        user_id = None
        actual_username = username or str(user_id_or_name or 'Player')
        
        if user_id_or_name:
            if str(user_id_or_name).isdigit():
                user_row = conn.execute(
                    "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at FROM users WHERE id = ? OR username = ? COLLATE NOCASE",
                    (int(user_id_or_name), str(user_id_or_name))
                ).fetchone()
            else:
                user_row = conn.execute(
                    "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at FROM users WHERE username = ? COLLATE NOCASE",
                    (str(user_id_or_name),)
                ).fetchone()

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        curr_offenses = 0
        last_to_str = None
        
        if user_row:
            user_id = user_row['id']
            actual_username = user_row['username']
            curr_offenses = user_row['timeout_offense_count'] or 0
            last_to_str = user_row['last_timeout_at']

        if client_ip and curr_offenses == 0:
            ip_row = conn.execute("SELECT timeout_offense_count, last_timeout_at FROM ip_timeouts WHERE ip_address = ?", (client_ip,)).fetchone()
            if ip_row:
                curr_offenses = ip_row['timeout_offense_count'] or 0
                if not last_to_str:
                    last_to_str = ip_row['last_timeout_at']

        # Calculate decay: 1 offense level reduction per 24 hours of good behavior
        if last_to_str:
            last_dt = parse_timeout_datetime(last_to_str)
            if last_dt:
                elapsed_hours = (now_utc - last_dt).total_seconds() / 3600.0
                decay_levels = int(elapsed_hours // 24)
                curr_offenses = max(0, curr_offenses - decay_levels)

        new_offenses = curr_offenses + 1
        duration_minutes = 10 * (2 ** (new_offenses - 1))
        # Cap duration at 7 days (10,080 minutes)
        duration_minutes = min(10080, duration_minutes)

        duration_str = format_duration_string(duration_minutes)
        timeout_until_dt = now_utc + datetime.timedelta(minutes=duration_minutes)
        timeout_until_str = timeout_until_dt.strftime('%Y-%m-%d %H:%M:%S')
        now_str = now_utc.strftime('%Y-%m-%d %H:%M:%S')

        # Update users table if user_id exists
        if user_id:
            conn.execute("""
                UPDATE users 
                SET timeout_until = ?, timeout_offense_count = ?, last_timeout_at = ?, timeout_reason = ?
                WHERE id = ?
            """, (timeout_until_str, new_offenses, now_str, reason, user_id))

        # Record IP timeout
        if client_ip:
            conn.execute("""
                INSERT OR REPLACE INTO ip_timeouts (ip_address, timeout_until, timeout_offense_count, last_timeout_at, timeout_reason)
                VALUES (?, ?, ?, ?, ?)
            """, (client_ip, timeout_until_str, new_offenses, now_str, reason))
            IP_TIMEOUTS_CACHE[client_ip] = (timeout_until_dt, new_offenses, reason)

        conn.commit()

        # Evict user from active game rooms
        if user_id:
            for room in list(room_manager.rooms.values()):
                if any(str(p.user_id) == str(user_id) for p in room.players):
                    room.add_chat_message("System", f"{actual_username} has been placed on timeout ({duration_str}) for community rule violations.", is_system=True)
                    if not hasattr(room, 'evicted_users'):
                        room.evicted_users = {}
                    room.evicted_users[str(user_id)] = f"timeout:{duration_str}|{reason}"
                    room.remove_player(user_id, force=True)
            cleanup_user_rooms_entirely(user_id)

        print(f"[Automated Penalty] Issued to {actual_username} (IP: {client_ip}) for {duration_str} (Offense #{new_offenses}). Reason: {reason}")
        return {
            'timed_out': True,
            'duration_minutes': duration_minutes,
            'duration_str': duration_str,
            'offense_count': new_offenses,
            'timeout_until': timeout_until_str,
            'reason': reason
        }
    except Exception as e:
        print(f"[apply_automated_penalty] Error: {e}")
        return None
    finally:
        if close_conn:
            conn.close()


_FLOOD_TIMESTAMPS = {} # key -> deque([t1, t2, ...], maxlen=10)
_RECENT_CHAT_HASHES = {} # key -> deque([(t, text_hash), ...], maxlen=10)
_FORUM_RECENT_HASHES = {} # key -> deque([(t, text_hash), ...], maxlen=10)

def check_flood_and_spam(user_id, client_ip, text, context='chat'):
    """
    Checks for rapid flooding, duplicate message spam, and commercial ad patterns.
    Returns: (is_blocked, error_message, is_punishable_offense)
    """
    key = str(user_id) if user_id else str(client_ip or 'unknown')
    now = time.time()

    # 1. Commercial Ad / Scam Link regex detection
    ad_patterns = [
        r'(?:https?://)?(?:t\.me|telegram\.me)/(?:joinchat/)?[a-zA-Z0-9_\+]+',
        r'(?:https?://)?(?:chat\.)?whatsapp\.com/[a-zA-Z0-9]+',
        r'(?:https?://)?discord(?:\.gg|app\.com/invite)/[a-zA-Z0-9]+',
        r'\b(?:free\s+crypto|airdrop\s+usdt|claim\s+usdt|whatsapp\s+\+?[0-9]{7,}|call\s+girl|escort\s+service)\b',
    ]
    for pat in ad_patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True, "Commercial advertisements, offsite invite links, and spam promotions are strictly prohibited.", True

    # 2. Duplicate message check
    import hashlib
    norm_text = re.sub(r'\s+', ' ', text.strip().lower())
    if len(norm_text) >= 3:
        msg_hash = hashlib.md5(norm_text.encode('utf-8')).hexdigest()
        
        if context == 'chat':
            if key not in _RECENT_CHAT_HASHES:
                from collections import deque
                _RECENT_CHAT_HASHES[key] = deque(maxlen=10)
            hq = _RECENT_CHAT_HASHES[key]
            recent_matches = [t for (t, h) in hq if h == msg_hash and (now - t) < 120]
            hq.append((now, msg_hash))
            if len(recent_matches) >= 3:
                # 4th attempt: punishable offense
                return True, "Automated penalty: Repeated spam messages.", True
            elif len(recent_matches) >= 2:
                # 3rd attempt: warning block
                return True, "Please do not repeat the same message.", False

        elif context in ('forum', 'profile'):
            if key not in _FORUM_RECENT_HASHES:
                from collections import deque
                _FORUM_RECENT_HASHES[key] = deque(maxlen=10)
            hq = _FORUM_RECENT_HASHES[key]
            recent_matches = [t for (t, h) in hq if h == msg_hash and (now - t) < 300]
            hq.append((now, msg_hash))
            if len(recent_matches) >= 1:
                return True, "Duplicate post detected. Please do not submit identical threads, comments, or bios.", False

    # 3. Rapid Flood check (only for chat)
    if context == 'chat':
        if key not in _FLOOD_TIMESTAMPS:
            from collections import deque
            _FLOOD_TIMESTAMPS[key] = deque(maxlen=10)
        q = _FLOOD_TIMESTAMPS[key]
        q.append(now)
        # If > 4 messages within 3.0 seconds -> rate limit
        if len(q) >= 4 and (now - q[-4]) < 3.0:
            return True, "You are sending messages too fast. Please wait a moment.", False

    return False, "", False


@app.route('/api/mods/timeout_user', methods=['POST'])
@login_required
def timeout_user_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.json or {}
    username = (data.get('username') or '').strip()
    reason = (data.get('reason') or 'Moderator timeout').strip()
    custom_hours = data.get('hours')
    
    if not username:
        return jsonify({'error': 'Username required'}), 400
        
    if username.lower() in ('jeffbabiak', 'jeffb', 'system'):
        return jsonify({'error': 'Cannot timeout protected administrator'}), 403

    # Only jeffb can timeout another moderator
    caller = session.get('username', '').strip().lower()
    if username.lower() in get_moderators() and caller not in ('jeffb', 'jeffbabiak', 'system'):
        return jsonify({'error': 'Only jeffb can timeout another moderator'}), 403

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        user_row = conn.execute(
            "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at FROM users WHERE username = ? COLLATE NOCASE",
            (username,)
        ).fetchone()
        if not user_row:
            return jsonify({'error': 'User not found'}), 404
            
        user_id = user_row['id']
        actual_username = user_row['username']
        curr_offenses = user_row['timeout_offense_count'] or 0
        last_to_str = user_row['last_timeout_at']
        
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        
        # Calculate decay: 1 offense level reduction per 24 hours elapsed without an offense
        if last_to_str:
            last_dt = parse_timeout_datetime(last_to_str)
            if last_dt:
                elapsed_hours = (now_utc - last_dt).total_seconds() / 3600.0
                decay_levels = int(elapsed_hours // 24)
                curr_offenses = max(0, curr_offenses - decay_levels)
                
        new_offenses = curr_offenses + 1
        
        # If moderator specified explicit hours, calculate duration from hours
        if custom_hours is not None and str(custom_hours).strip() != '':
            try:
                parsed_hours = float(custom_hours)
                if parsed_hours <= 0:
                    return jsonify({'error': 'Timeout hours must be greater than 0'}), 400
                duration_minutes = int(round(parsed_hours * 60))
                # Cap duration at 30 days (43,200 minutes)
                duration_minutes = min(43200, duration_minutes)
            except ValueError:
                return jsonify({'error': 'Invalid hours format'}), 400
        else:
            duration_minutes = 10 * (2 ** (new_offenses - 1))
            # Cap default exponential duration at 7 days (10,080 minutes)
            duration_minutes = min(10080, duration_minutes)
        
        duration_str = format_duration_string(duration_minutes)
        timeout_until_dt = now_utc + datetime.timedelta(minutes=duration_minutes)
        timeout_until_str = timeout_until_dt.strftime('%Y-%m-%d %H:%M:%S')
        now_str = now_utc.strftime('%Y-%m-%d %H:%M:%S')
        
        conn.execute("""
            UPDATE users 
            SET timeout_until = ?, timeout_offense_count = ?, last_timeout_at = ?, timeout_reason = ?
            WHERE id = ?
        """, (timeout_until_str, new_offenses, now_str, reason, user_id))
        conn.commit()
        
        # In-memory kick from active rooms + broadcast notice in game room
        kicked_from_room = False
        for room in list(room_manager.rooms.values()):
            is_in_room = any(str(p.user_id) == str(user_id) for p in room.players)
            if is_in_room:
                kicked_from_room = True
                # Broadcast notice to everyone in the game room
                room.add_chat_message("System", f"{actual_username} has been kicked from all rooms for {duration_str}.", is_system=True)
                # Set eviction tag for user with duration and custom reason
                if not hasattr(room, 'evicted_users'):
                    room.evicted_users = {}
                room.evicted_users[str(user_id)] = f"timeout:{duration_str}|{reason}"
                room.remove_player(user_id, force=True)
                
        cleanup_user_rooms_entirely(user_id)
        
        return jsonify({
            'success': True,
            'message': f"User {actual_username} timed out for {duration_str} (Offense #{new_offenses}).",
            'duration': duration_str,
            'duration_minutes': duration_minutes,
            'offense_count': new_offenses,
            'timeout_until': timeout_until_str,
            'kicked_from_room': kicked_from_room
        })
    except Exception as e:
        print(f"[timeout_user_api] Error: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/user/my_timeout_status', methods=['GET'])
def get_my_timeout_status():
    user_id = session.get('user_id') or session.get('username')
    client_ip = get_client_ip(request)
    u_lower = (session.get('username') or '').strip().lower()

    # Check permanent ban first
    if (client_ip and client_ip in BANNED_IPS_CACHE) or (u_lower and u_lower in BANNED_USERNAMES_REASONS):
        ban_reason = (u_lower and BANNED_USERNAMES_REASONS.get(u_lower)) or BANNED_IPS_REASONS.get(client_ip) or "Violation of community rules"
        return jsonify({
            'banned': True,
            'is_banned': True,
            'ban_reason': ban_reason,
            'timed_out': True,
            'remaining': 'Permanent Ban',
            'remaining_seconds': 0,
            'reason': ban_reason,
            'timeout_reason': ban_reason
        })

    if not user_id and not client_ip:
        return jsonify({'timed_out': False, 'banned': False, 'is_banned': False, 'remaining': '', 'remaining_seconds': 0, 'reason': '', 'timeout_reason': ''})
    is_to, diff_sec, rem_str, to_until, count, reason_val = check_user_timeout(user_id, client_ip=client_ip)
    return jsonify({
        'timed_out': is_to,
        'banned': False,
        'is_banned': False,
        'remaining': rem_str,
        'remaining_seconds': diff_sec,
        'timeout_until': to_until,
        'offense_count': count,
        'reason': reason_val or '',
        'timeout_reason': reason_val or ''
    })


@app.route('/api/mods/lift_timeout', methods=['POST'])
@login_required
def lift_timeout_api():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    data = request.json or {}
    username = (data.get('username') or '').strip()
    if not username:
        return jsonify({'error': 'Username required'}), 400
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cursor = conn.execute("SELECT id, username FROM users WHERE username = ? COLLATE NOCASE", (username,))
        row = cursor.fetchone()
        if not row:
            return jsonify({'error': 'User not found'}), 404
        user_id, actual_name = row[0], row[1]
        conn.execute("""
            UPDATE users 
            SET timeout_until = NULL, timeout_offense_count = 0, last_timeout_at = NULL, timeout_reason = NULL 
            WHERE id = ?
        """, (user_id,))
        conn.commit()
        return jsonify({
            'success': True, 
            'message': f"Timeout lifted for {actual_name}. Timeout offense history has been reset back to 10 minutes."
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/mods/user_timeout_status/<username>', methods=['GET'])
@login_required
def get_user_timeout_status(username):
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    username = username.strip()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT id, username, timeout_until, timeout_offense_count, last_timeout_at, timeout_reason FROM users WHERE username = ? COLLATE NOCASE",
            (username,)
        ).fetchone()
        if not row:
            return jsonify({'error': 'User not found'}), 404
            
        user_id = row['id']
        actual_name = row['username']
        offenses = row['timeout_offense_count'] or 0
        last_to = row['last_timeout_at']
        to_until = row['timeout_until']
        
        # Calculate decayed current offenses
        decayed_offenses = offenses
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        if last_to:
            last_dt = parse_timeout_datetime(last_to)
            if last_dt:
                elapsed_hours = (now_utc - last_dt).total_seconds() / 3600.0
                decay_levels = int(elapsed_hours // 24)
                decayed_offenses = max(0, offenses - decay_levels)
                
        next_duration_mins = 10 * (2 ** max(0, decayed_offenses))
        next_duration_str = format_duration_string(next_duration_mins)
        
        to_res = check_user_timeout(user_id)
        is_to = to_res[0] if to_res else False
        rem_str = to_res[2] if to_res and len(to_res) > 2 else ''
        return jsonify({
            'username': actual_name,
            'is_timed_out': is_to,
            'remaining': rem_str,
            'timeout_until': to_until,
            'offense_count': offenses,
            'effective_offenses': decayed_offenses,
            'next_duration': next_duration_str,
            'last_timeout_at': last_to,
            'reason': row['timeout_reason']
        })
    finally:
        conn.close()


@app.route('/api/mods/lobby-notice', methods=['GET'])
def get_lobby_notice():
    notice_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'lobby_notice.txt')
    if not os.path.exists(notice_path):
        return jsonify({'notice': '', 'notice_id': 0})
    try:
        mtime = os.path.getmtime(notice_path)
        with open(notice_path, 'r', encoding='utf-8') as f:
            notice = f.read().strip()
        return jsonify({'notice': notice, 'notice_id': int(mtime)})
    except:
        return jsonify({'notice': '', 'notice_id': 0})

@app.route('/api/mods/lobby-notice/update', methods=['POST'])
@login_required
def update_lobby_notice():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.get_json()
    notice = data.get('notice', '').strip()
    
    notice_dir = os.path.join(os.path.dirname(__file__), 'dictionaries')
    if not os.path.exists(notice_dir):
        os.makedirs(notice_dir)
        
    notice_path = os.path.join(notice_dir, 'lobby_notice.txt')
    try:
        with open(notice_path, 'w', encoding='utf-8') as f:
            f.write(notice)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500



# --- DONATION MANAGEMENT MOD ROUTES ---

@app.route('/api/mods/donations/list', methods=['GET'])
@login_required
def list_mod_donations():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute("""
            SELECT id, user_id, donor_name, amount, is_anonymous, status, timestamp
            FROM donations
            ORDER BY timestamp DESC
        """)
        rows = cursor.fetchall()
        donations = [dict(r) for r in rows]
        return jsonify({'donations': donations})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/mods/donations/add', methods=['POST'])
@login_required
def add_mod_donation():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    data = request.json or {}
    donor_name = (data.get('donor_name') or '').strip()
    amount = data.get('amount')
    is_anonymous = 1 if data.get('is_anonymous') else 0
    timestamp = data.get('timestamp') or datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')

    if not donor_name:
        return jsonify({'error': 'Donor name or username is required.'}), 400
    try:
        amount = float(amount)
        if amount <= 0:
            return jsonify({'error': 'Donation amount must be greater than $0.'}), 400
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid donation amount.'}), 400

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user_row = conn.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (donor_name,)).fetchone()
        user_id = user_row[0] if user_row else None

        conn.execute("""
            INSERT INTO donations (user_id, donor_name, amount, is_anonymous, status, timestamp)
            VALUES (?, ?, ?, ?, 'confirmed', ?)
        """, (user_id, donor_name, amount, is_anonymous, timestamp))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/mods/donations/delete', methods=['POST'])
@login_required
def delete_mod_donation():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    data = request.json or {}
    donation_id = data.get('id')
    if not donation_id:
        return jsonify({'error': 'Donation ID is required.'}), 400

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute("DELETE FROM donations WHERE id = ?", (donation_id,))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


# --- RATING ADJUSTMENT BY CONSTANT PARAMETERS ---

VALID_CONSTANT_CONFIGS = [
    # Accumulative (ACC)
    'accumulative|4x4|45',
    'accumulative|4x4|180',
    'accumulative|4x4|600',
    'accumulative|4x6|45',
    'accumulative|4x6|180',
    'accumulative|4x6|600',
    'accumulative|5x7|45',
    'accumulative|5x7|180',
    'accumulative|5x7|600',
    'accumulative|6x8|45',
    'accumulative|6x8|180',
    'accumulative|6x8|600',
    
    # First Come First Serve (FCFS)
    'fcfs|4x4|45',
    'fcfs|4x4|180',
    'fcfs|4x6|45',
    'fcfs|4x6|180',
    'fcfs|5x7|45',
    'fcfs|5x7|180',
    'fcfs|6x8|45',
    'fcfs|6x8|180',
    
    # Split Points
    'split|4x4|45',
    'split|4x4|180',
    'split|4x6|45',
    'split|4x6|180',
    'split|5x7|45',
    'split|5x7|180',
    'split|6x8|45',
    'split|6x8|180',
    
    # Cube (3D)
    '3d|3x3x3|180',
    '3d|3x3x3|300',
    '3d|3x3x3|600'
]

def format_config_label(config_key: str) -> str:
    parts = config_key.split('|')
    if len(parts) >= 3:
        game_type, board_dims, time_limit = parts[0], parts[1], parts[2]
        gt_lower = game_type.lower()
        if gt_lower == 'accumulative':
            gt_label = 'ACC'
        elif gt_lower == 'fcfs':
            gt_label = 'FCFS'
        elif gt_lower == 'split':
            gt_label = 'Split'
        elif gt_lower in ('cube', '3d'):
            gt_label = 'Cube'
        else:
            gt_label = game_type.upper()

        try:
            sec = int(time_limit)
            if sec == 180:
                t_label = "3m"
            elif sec == 45:
                t_label = "45s"
            elif sec >= 60 and sec % 60 == 0:
                t_label = f"{sec // 60}m"
            else:
                t_label = f"{sec}s"
        except (ValueError, TypeError):
            t_label = str(time_limit)

        return f"{gt_label} {board_dims} {t_label}"
    return config_key


def get_user_config_rating_data(conn, user_id, config_key, is_24h=False):
    """
    Returns dict:
      {
        'rating': int,
        'is_unrated': bool,
        'provisional_games': int,
        'provisional_ratings_sum': float,
        'provisional_rating': float,
        'config_games_played': int
      }
    If no record exists and unrated_placement_enabled is active for config_key, initializes unrated state.
    """
    if is_24h:
        cur = conn.execute('SELECT rating, COALESCE(games_played, 0) FROM users WHERE id = ?', (user_id,))
        row = cur.fetchone()
        r = row[0] if (row and row[0] is not None) else 1200
        gp = row[1] if (row and row[1] is not None) else 0
        return {
            'rating': r,
            'is_unrated': False,
            'provisional_games': 0,
            'provisional_ratings_sum': 0.0,
            'provisional_rating': 1200.0,
            'config_games_played': gp
        }

    cube_alias = config_key.replace('3d|', 'cube|', 1) if config_key.startswith('3d|') else config_key.replace('cube|', '3d|', 1)
    pol_cur = conn.execute('''
        SELECT unrated_placement_enabled FROM constant_config_policies
        WHERE config_key = ? OR config_key = ?
    ''', (config_key, cube_alias))
    pol_row = pol_cur.fetchone()
    is_policy_active = bool(pol_row and pol_row[0])

    rh_games = 0
    try:
        parts = config_key.lower().split('|')
        if len(parts) >= 3:
            gt_raw, dims_raw, dur_raw = parts[0], parts[1], int(parts[2])
            gt_1 = 'classic' if gt_raw == 'accumulative' else ('cube' if gt_raw in ('3d', 'cube') else gt_raw)
            gt_2 = 'accumulative' if gt_raw == 'accumulative' else ('3d' if gt_raw in ('3d', 'cube') else gt_raw)
            # User Mandate: Don't count a user's play if nobody is in the room. Only count rounds with other human players.
            rh_cur = conn.execute('''
                SELECT COUNT(DISTINCT rh.id) FROM round_history rh
                WHERE rh.user_id = ? AND LOWER(rh.game_type) IN (?, ?) AND LOWER(rh.board_dimensions) = ? AND rh.round_duration = ?
                  AND EXISTS (
                      SELECT 1 FROM round_history rh2
                      WHERE rh2.room_id = rh.room_id AND rh2.round_number = rh.round_number AND rh2.user_id != rh.user_id AND rh2.total_score > 0
                  )
            ''', (user_id, gt_1, gt_2, dims_raw, dur_raw))
            rh_row = rh_cur.fetchone()
            if rh_row and rh_row[0]:
                rh_games = int(rh_row[0])
    except Exception:
        pass

    cur = conn.execute('''
        SELECT rating, COALESCE(is_unrated, 0), COALESCE(provisional_games, 0),
               COALESCE(provisional_ratings_sum, 0.0), COALESCE(provisional_rating, 1200.0),
               COALESCE(games_played, 0)
        FROM user_ratings WHERE user_id = ? AND (config_key = ? OR config_key = ?)
        ORDER BY games_played DESC LIMIT 1
    ''', (user_id, config_key, cube_alias))
    row = cur.fetchone()
    if row:
        r = row[0] if row[0] is not None else 1200
        is_unr = bool(row[1])
        prov_g = row[2]
        prov_sum = row[3]
        prov_r = row[4]
        ur_games = row[5] or 0
        cfg_games = max(ur_games, rh_games)
        # 10-Round Zero-Change Equilibrium Estimation:
        # Placement is only complete once prov_g >= 10 rounds played with established rated opponents,
        # or if rating has already moved away from 1200. Solo rounds or rounds without established opponents
        # must NEVER disqualify or prematurely revert an unrated player back to 1200.
        # User Mandate: If the user in the room is present when the switch is toggled,
        # keep them Unrated from thereon and let them finish their 10 rounds.
        if prov_g >= 10 or r != 1200:
            is_unr = False
        elif (is_policy_active or is_unr or prov_g > 0) and r == 1200 and prov_g < 10:
            is_unr = True
            # Persist unrated state if not yet marked in DB so state survives subsequent policy toggle changes
            if not bool(row[1]):
                try:
                    conn.execute('UPDATE user_ratings SET is_unrated = 1 WHERE user_id = ? AND (config_key = ? OR config_key = ?)', (user_id, config_key, cube_alias))
                    conn.commit()
                except Exception:
                    pass
        else:
            is_unr = False
        return {
            'rating': r,
            'is_unrated': is_unr,
            'provisional_games': prov_g,
            'provisional_ratings_sum': prov_sum,
            'provisional_rating': prov_r,
            'config_games_played': cfg_games
        }

    if is_policy_active:
        try:
            conn.execute('''
                INSERT INTO user_ratings (user_id, config_key, rating, is_unrated, provisional_games, provisional_ratings_sum, provisional_rating, games_played)
                VALUES (?, ?, 1200, 1, 0, 0.0, 1200.0, 0)
                ON CONFLICT(user_id, config_key) DO UPDATE SET
                    is_unrated = 1
                WHERE user_ratings.provisional_games < 10 AND user_ratings.rating = 1200
            ''', (user_id, config_key))
            conn.commit()
        except Exception:
            pass
        return {
            'rating': 1200,
            'is_unrated': True,
            'provisional_games': 0,
            'provisional_ratings_sum': 0.0,
            'provisional_rating': 1200.0,
            'config_games_played': rh_games
        }
    else:
        return {
            'rating': 1200,
            'is_unrated': False,
            'provisional_games': 0,
            'provisional_ratings_sum': 0.0,
            'provisional_rating': 1200.0,
            'config_games_played': rh_games
        }


@app.route('/api/mods/rating-configs', methods=['GET'])
@login_required
def get_rating_configs():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403

    conn = get_db_connection()
    try:
        # 1. Total multiplayer games played per user/config in round_history (at least 1 other player)
        rh_cur = conn.execute('''
            SELECT rh.user_id, LOWER(rh.game_type), LOWER(rh.board_dimensions), rh.round_duration, COUNT(DISTINCT rh.id)
            FROM round_history rh
            WHERE EXISTS (
                SELECT 1 FROM round_history rh2
                WHERE rh2.room_id = rh.room_id
                  AND rh2.round_number = rh.round_number
                  AND rh2.timestamp = rh.timestamp
                  AND rh2.user_id != rh.user_id
            )
            GROUP BY rh.user_id, LOWER(rh.game_type), LOWER(rh.board_dimensions), rh.round_duration
        ''')
        rh_counts = {}
        for r_uid, r_gt, r_dims, r_dur, r_cnt in rh_cur.fetchall():
            canon_gt = 'accumulative' if r_gt in ('classic', 'accumulative') else ('3d' if r_gt in ('3d', 'cube') else r_gt)
            k1 = f"{canon_gt}|{r_dims}|{r_dur}"
            rh_counts[(r_uid, k1)] = rh_counts.get((r_uid, k1), 0) + r_cnt

        # 2. Currently playing users by constant parameter config
        current_players_by_cfg = {}
        all_current_uids = set()
        try:
            from game_room import room_manager
            if room_manager and hasattr(room_manager, 'rooms'):
                for room in list(room_manager.rooms.values()):
                    if getattr(room, 'is_closing', False) or getattr(room, 'state', '') == 'finished':
                        continue
                    r_gt = str(getattr(room, 'game_type', '')).lower()
                    canon_gt = 'accumulative' if r_gt in ('classic', 'accumulative') else ('3d' if r_gt in ('3d', 'cube') else r_gt)
                    dims = str(getattr(room, 'board_dimensions', '')).lower()
                    dur = str(getattr(room, 'time_limit', ''))
                    r_cfg = f"{canon_gt}|{dims}|{dur}"

                    players = getattr(room, 'players', []) or []
                    for p in players:
                        if getattr(p, 'is_ai', False) or getattr(p, 'has_abandoned', False):
                            continue
                        u_name = getattr(p, 'username', '')
                        if u_name == 'System':
                            continue
                        u_id = getattr(p, 'user_id', None)
                        ident = u_id if (u_id is not None and u_id not in (-1, 0)) else u_name
                        if ident:
                            current_players_by_cfg.setdefault(r_cfg, set()).add(ident)
                            all_current_uids.add(ident)
        except Exception as e_room:
            print(f"[get_rating_configs] Error querying room_manager: {e_room}")

        # 3. Users who played today by constant parameter config
        chicago_now = datetime.datetime.now(DAILY_TZ)
        chicago_today_str = chicago_now.strftime('%Y-%m-%d')
        history_today_by_cfg = {}
        all_today_uids = set(all_current_uids)

        rh_today_cur = conn.execute('''
            SELECT user_id, LOWER(game_type), LOWER(board_dimensions), round_duration
            FROM round_history
            WHERE date(timestamp) = ? OR (typeof(timestamp) = 'integer' AND date(timestamp, 'unixepoch') = ?)
        ''', (chicago_today_str, chicago_today_str))

        for r_uid, r_gt, r_dims, r_dur in rh_today_cur.fetchall():
            canon_gt = 'accumulative' if r_gt in ('classic', 'accumulative') else ('3d' if r_gt in ('3d', 'cube') else r_gt)
            k_today = f"{canon_gt}|{r_dims}|{r_dur}"
            history_today_by_cfg.setdefault(k_today, set()).add(r_uid)
            all_today_uids.add(r_uid)

        # Include players who entered/played a constant parameter room today even if they left before finishing a round
        try:
            dc_cur = conn.execute('''
                SELECT config_key, player_ident
                FROM constant_config_daily_players
                WHERE date_str = ?
            ''', (chicago_today_str,))
            for d_cfg, d_ident in dc_cur.fetchall():
                ident_str = str(d_ident).strip()
                ident_val = int(ident_str) if ident_str.lstrip('-').isdigit() else ident_str
                history_today_by_cfg.setdefault(d_cfg, set()).add(ident_val)
                all_today_uids.add(ident_val)
        except Exception:
            pass

        # 4. User ratings breakdown
        cur = conn.execute('''
            SELECT ur.config_key, ur.user_id, ur.rating,
                   COALESCE(ur.games_played, 0) as ur_games,
                   COALESCE(ur.is_unrated, 0) as is_unrated
            FROM user_ratings ur
            JOIN users u ON ur.user_id = u.id
        ''')
        rows = cur.fetchall()

        pol_cur = conn.execute('SELECT config_key, unrated_placement_enabled FROM constant_config_policies')
        policy_map = {r[0]: bool(r[1]) for r in pol_cur.fetchall()}

        cfg_stats = {}
        established_users_by_cfg = {}
        seen_user_cfg = set()
        for row in rows:
            raw_cfg, uid, rating, ur_games, is_unr = row[0], row[1], row[2], (row[3] or 0), bool(row[4])
            cfg = raw_cfg.replace('cube|', '3d|', 1) if raw_cfg.startswith('cube|') else raw_cfg
            if (uid, cfg) in seen_user_cfg:
                continue
            seen_user_cfg.add((uid, cfg))

            mp_games = rh_counts.get((uid, cfg.lower()), 0)

            if cfg not in cfg_stats:
                cfg_stats[cfg] = {
                    'total_users': 0,
                    'count_1200': 0,
                    'unestablished_1200': 0,
                    'established_1200': 0,
                    'unrated_users': 0,
                    'established_ratings': []
                }
            s = cfg_stats[cfg]
            s['total_users'] += 1
            if is_unr:
                s['unrated_users'] += 1
            elif rating == 1200:
                s['count_1200'] += 1
                if mp_games >= 50:
                    s['established_1200'] += 1
                    s['established_ratings'].append(rating)
                    established_users_by_cfg.setdefault(cfg, set()).add(uid)
                else:
                    s['unestablished_1200'] += 1
            elif mp_games >= 50:
                s['established_ratings'].append(rating)
                established_users_by_cfg.setdefault(cfg, set()).add(uid)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

    result = []
    total_1200_count = 0
    total_unest_1200 = 0
    total_est_1200 = 0
    total_established_count = 0
    total_unrated_placement_configs = 0
    all_current_established_uids = set()

    for k in VALID_CONSTANT_CONFIGS:
        s = cfg_stats.get(k)
        if not s and k.startswith('3d|'):
            cube_alias = k.replace('3d|', 'cube|', 1)
            s = cfg_stats.get(cube_alias)

        if s:
            established_cnt = len(s['established_ratings'])
            avg_rating = round(sum(s['established_ratings']) / established_cnt, 1) if established_cnt > 0 else None
            count_1200 = s['count_1200']
            unest_1200 = s['unestablished_1200']
            est_1200 = s['established_1200']
        else:
            established_cnt = 0
            avg_rating = None
            count_1200 = 0
            unest_1200 = 0
            est_1200 = 0

        unrated_placement = bool(
            policy_map.get(k) or
            (k.startswith('3d|') and policy_map.get(k.replace('3d|', 'cube|', 1))) or
            (k.startswith('cube|') and policy_map.get(k.replace('cube|', '3d|', 1)))
        )
        if unrated_placement:
            total_unrated_placement_configs += 1

        total_1200_count += count_1200
        total_unest_1200 += unest_1200
        total_est_1200 += est_1200
        total_established_count += established_cnt

        # Calculate currently playing users for this config (and how many are established in it)
        playing_set = set(current_players_by_cfg.get(k, set()))
        if k.startswith('3d|'):
            playing_set |= current_players_by_cfg.get(k.replace('3d|', 'cube|', 1), set())
        elif k.startswith('cube|'):
            playing_set |= current_players_by_cfg.get(k.replace('cube|', '3d|', 1), set())
        playing_now = len(playing_set)

        est_user_set = set(established_users_by_cfg.get(k, set()))
        if k.startswith('3d|'):
            est_user_set |= established_users_by_cfg.get(k.replace('3d|', 'cube|', 1), set())
        elif k.startswith('cube|'):
            est_user_set |= established_users_by_cfg.get(k.replace('cube|', '3d|', 1), set())
        playing_established_set = playing_set & est_user_set
        playing_established = len(playing_established_set)
        all_current_established_uids |= playing_established_set

        # Calculate users who played today (completed rounds today + currently playing)
        today_set = set(history_today_by_cfg.get(k, set()))
        if k.startswith('3d|'):
            today_set |= history_today_by_cfg.get(k.replace('3d|', 'cube|', 1), set())
        elif k.startswith('cube|'):
            today_set |= history_today_by_cfg.get(k.replace('cube|', '3d|', 1), set())
        today_set |= playing_set
        played_today = len(today_set)

        result.append({
            'key': k,
            'label': format_config_label(k),
            'user_count': established_cnt,
            'established_count': established_cnt,
            'count_1200': count_1200,
            'unestablished_1200': unest_1200,
            'established_1200': est_1200,
            'avg_rating': avg_rating,
            'unrated_placement': unrated_placement,
            'playing_now': playing_now,
            'playing_established': playing_established,
            'played_today': played_today
        })

    return jsonify({
        'configs': result,
        'is_root': (session.get('username') or '').strip().lower() == 'jeffb',
        'totals': {
            'established_count': total_established_count,
            'count_1200': total_1200_count,
            'unestablished_1200': total_unest_1200,
            'established_1200': total_est_1200,
            'unrated_placement_configs': total_unrated_placement_configs,
            'total_playing_now': len(all_current_uids),
            'total_playing_established': len(all_current_established_uids),
            'total_played_today': len(all_today_uids)
        }
    })


_LAST_RATING_ADJ_LOCK = threading.Lock()
_LAST_RATING_ADJ_STATE = {'signature': None, 'ts': 0.0, 'response': None}


@app.route('/api/mods/adjust-ratings', methods=['POST'])
@login_required
def adjust_ratings_by_config():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can adjust ratings.'}), 403

    data = request.json or {}
    try:
        delta = int(data.get('delta'))
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid delta value. Must be a non-zero integer.'}), 400

    if delta == 0:
        return jsonify({'error': 'Delta cannot be zero.'}), 400

    configs = data.get('configs')
    if not isinstance(configs, list) or len(configs) == 0:
        return jsonify({'error': 'Please select at least one configuration to adjust.'}), 400

    valid_set = set(VALID_CONSTANT_CONFIGS)
    sanitized_configs = [str(c).strip() for c in configs if str(c).strip() in valid_set or str(c).strip().replace('cube|', '3d|', 1) in valid_set]
    if not sanitized_configs:
        return jsonify({'error': 'No valid constant parameter configurations selected.'}), 400

    req_sig = (delta, tuple(sorted(sanitized_configs)))
    now_ts = time.time()
    with _LAST_RATING_ADJ_LOCK:
        if _LAST_RATING_ADJ_STATE['signature'] == req_sig and (now_ts - _LAST_RATING_ADJ_STATE['ts']) < 3.0 and _LAST_RATING_ADJ_STATE['response']:
            return jsonify(_LAST_RATING_ADJ_STATE['response'])
        _LAST_RATING_ADJ_STATE['signature'] = req_sig
        _LAST_RATING_ADJ_STATE['ts'] = now_ts

    db_configs_to_update = list(sanitized_configs)
    for c in list(db_configs_to_update):
        if c.startswith('3d|'):
            cube_alias = c.replace('3d|', 'cube|', 1)
            if cube_alias not in db_configs_to_update:
                db_configs_to_update.append(cube_alias)

    conn = get_db_connection()
    total_users_affected = 0
    try:
        for cfg in db_configs_to_update:
            parts = cfg.lower().split('|')
            gt_raw, dims_raw, dur_raw = parts[0], parts[1], int(parts[2])
            gt_1 = 'classic' if gt_raw == 'accumulative' else ('cube' if gt_raw in ('3d', 'cube') else gt_raw)
            gt_2 = 'accumulative' if gt_raw == 'accumulative' else ('3d' if gt_raw in ('3d', 'cube') else gt_raw)
            cur = conn.execute('''
                UPDATE user_ratings
                SET rating = MAX(1, rating + ?)
                WHERE config_key = ?
                  AND COALESCE(is_unrated, 0) = 0
                  AND (
                      SELECT COUNT(DISTINCT rh.id)
                      FROM round_history rh
                      WHERE rh.user_id = user_ratings.user_id
                        AND LOWER(rh.game_type) IN (?, ?)
                        AND LOWER(rh.board_dimensions) = ?
                        AND rh.round_duration = ?
                        AND EXISTS (
                            SELECT 1 FROM round_history rh2
                            WHERE rh2.room_id = rh.room_id
                              AND rh2.round_number = rh.round_number
                              AND rh2.timestamp = rh.timestamp
                              AND rh2.user_id != rh.user_id
                        )
                  ) >= 50
            ''', (delta, cfg, gt_1, gt_2, dims_raw, dur_raw))
            total_users_affected += cur.rowcount

        for (uid_row,) in conn.execute('SELECT id FROM users WHERE id > 0').fetchall():
            recompute_global_user_rating(conn, uid_row)

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        conn.execute('''
            INSERT INTO rating_adjustments (admin_username, delta, configs_json, users_affected, timestamp)
            VALUES (?, ?, ?, ?, ?)
        ''', (session.get('username'), delta, json.dumps(sanitized_configs), total_users_affected, now_iso))
        conn.commit()
    except Exception as e:
        conn.rollback()
        return jsonify({'error': f"Database error during rating adjustment: {str(e)}"}), 500
    finally:
        conn.close()

    # Update active in-memory rooms immediately so live players see the update in <1s
    active_rooms_updated = 0
    try:
        from game_room import room_manager
        if 'room_manager' in globals() or room_manager:
            for r_id, room in list(room_manager.rooms.items()):
                gt = getattr(room, 'game_type', '').replace('solo_', '')
                rcfg = f"{gt}|{getattr(room, 'board_dimensions', '')}|{getattr(room, 'time_limit', '')}"
                is_matching = (rcfg in sanitized_configs) or (rcfg.startswith('cube|') and rcfg.replace('cube|', '3d|', 1) in sanitized_configs) or (rcfg.startswith('3d|') and rcfg.replace('3d|', 'cube|', 1) in sanitized_configs)
                if is_matching:
                    with getattr(room, 'lock', threading.Lock()):
                        for p in getattr(room, 'players', []):
                            if not getattr(p, 'is_ai', False) and not getattr(p, 'is_guest', False):
                                if getattr(p, 'is_unrated', False):
                                    continue
                                p_games = getattr(p, 'games_played', 0) or 0
                                if p.rating == 1200 and p_games <= 10:
                                    continue
                                p.rating = max(1, p.rating + delta)
                        if hasattr(room, 'players'):
                            room.players.sort(key=lambda p: p.rating, reverse=True)
                    active_rooms_updated += 1
    except Exception as r_err:
        print(f"[RatingAdjustment] Error updating active rooms: {r_err}")

    # Write to audit log
    try:
        with open(RATING_AUDIT_PATH, 'a') as log_f:
            log_f.write(f"[{time.time()}] ADMIN RATING ADJUSTMENT by {session.get('username')}: delta={delta:+d}, configs={sanitized_configs}, users_affected={total_users_affected}, active_rooms={active_rooms_updated}\n")
    except Exception as log_err:
        print(f"[RatingAdjustment] Error writing to rating audit log: {log_err}")

    resp_payload = {
        'success': True,
        'delta': delta,
        'configs': sanitized_configs,
        'users_affected': total_users_affected,
        'active_rooms_updated': active_rooms_updated
    }
    with _LAST_RATING_ADJ_LOCK:
        _LAST_RATING_ADJ_STATE['response'] = resp_payload
    return jsonify(resp_payload)


@app.route('/api/mods/toggle-unrated-placement', methods=['POST'])
@login_required
def toggle_unrated_placement():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can toggle rating placement switches.'}), 403

    data = request.json or {}
    configs = data.get('configs', [])
    enabled = bool(data.get('enabled', False))

    if not isinstance(configs, list) or len(configs) == 0:
        return jsonify({'error': 'Please select at least one configuration.'}), 400

    valid_set = set(VALID_CONSTANT_CONFIGS)
    sanitized_configs = [str(c).strip() for c in configs if str(c).strip() in valid_set or str(c).strip().replace('cube|', '3d|', 1) in valid_set]
    if not sanitized_configs:
        return jsonify({'error': 'No valid configurations provided.'}), 400

    conn = get_db_connection()
    try:
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for cfg in sanitized_configs:
            cube_alias = cfg.replace('3d|', 'cube|', 1) if cfg.startswith('3d|') else (cfg.replace('cube|', '3d|', 1) if cfg.startswith('cube|') else cfg)
            for c_val in set([cfg, cube_alias]):
                conn.execute('''
                    INSERT INTO constant_config_policies (config_key, unrated_placement_enabled, updated_at, updated_by)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(config_key) DO UPDATE SET
                        unrated_placement_enabled = excluded.unrated_placement_enabled,
                        updated_at = excluded.updated_at,
                        updated_by = excluded.updated_by
                ''', (c_val, 1 if enabled else 0, now_iso, session.get('username')))
        conn.commit()

        # User Mandate: If the user in the room is present when the switch is toggled,
        # keep them Unrated from thereon and let them finish their 10 rounds.
        if enabled:
            try:
                from game_room import room_manager
                if 'room_manager' in globals() or room_manager:
                    for r_id, room in list(room_manager.rooms.items()):
                        gt = getattr(room, 'game_type', '').replace('solo_', '')
                        rcfg = f"{gt}|{getattr(room, 'board_dimensions', '')}|{getattr(room, 'time_limit', '')}"
                        is_match = (rcfg in sanitized_configs) or (rcfg.startswith('cube|') and rcfg.replace('cube|', '3d|', 1) in sanitized_configs) or (rcfg.startswith('3d|') and rcfg.replace('3d|', 'cube|', 1) in sanitized_configs)
                        if is_match:
                            for p in getattr(room, 'players', []):
                                if not getattr(p, 'is_ai', False) and not getattr(p, 'is_guest', False):
                                    if getattr(p, 'rating', 1200) == 1200 and getattr(p, 'provisional_games', 0) < 10:
                                        p.is_unrated = True
                                        conn.execute('''
                                            INSERT INTO user_ratings (user_id, config_key, rating, is_unrated, provisional_games, provisional_ratings_sum, provisional_rating, games_played)
                                            VALUES (?, ?, 1200, 1, ?, ?, ?, 0)
                                            ON CONFLICT(user_id, config_key) DO UPDATE SET
                                                is_unrated = 1
                                            WHERE user_ratings.provisional_games < 10 AND user_ratings.rating = 1200
                                        ''', (p.user_id, rcfg, getattr(p, 'provisional_games', 0), getattr(p, 'provisional_ratings_sum', 0.0), getattr(p, 'provisional_rating', 1200.0)))
                    conn.commit()
            except Exception as active_err:
                print(f"[RatingPlacement] Error updating active room players on enable: {active_err}")
    except Exception as e:
        conn.rollback()
        return jsonify({'error': f"Database error toggling unrated placement: {str(e)}"}), 500
    finally:
        conn.close()

    # Log to audit log
    try:
        with open(RATING_AUDIT_PATH, 'a') as log_f:
            action_desc = "ENACTED" if enabled else "REVOKED"
            log_f.write(f"[{time.time()}] UNRATED PLACEMENT {action_desc} by {session.get('username')} for {len(sanitized_configs)} configs: {sanitized_configs}\n")
    except Exception as log_err:
        print(f"[RatingPlacement] Error writing to audit log: {log_err}")

    return jsonify({
        'success': True,
        'enabled': enabled,
        'configs': sanitized_configs
    })


@app.route('/api/mods/rating-adjustments/history', methods=['GET'])
@login_required
def get_rating_adjustment_history():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403

    conn = get_db_connection()
    try:
        cur = conn.execute('''
            SELECT id, admin_username, delta, configs_json, users_affected, timestamp
            FROM rating_adjustments
            ORDER BY id DESC
            LIMIT 20
        ''')
        rows = cur.fetchall()
        history = []
        for r in rows:
            try:
                cfgs = json.loads(r[3])
            except Exception:
                cfgs = [r[3]]
            history.append({
                'id': r[0],
                'admin_username': r[1],
                'delta': r[2],
                'configs': cfgs,
                'users_affected': r[4],
                'timestamp': r[5]
            })
        return jsonify({'history': history})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# MODS: Tally Divisions Board Hardness Controller & Config
# ---------------------------------------------------------------------------
@app.route('/api/mods/tally-divisions/status', methods=['GET'])
@login_required
def get_tally_divisions_status():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    import tally_divisions as td
    cfg = td.get_tally_config()
    current_user = (session.get('username') or '').strip().lower()
    return jsonify({
        'use_tally_divisions': cfg.get('use_tally_divisions', False),
        'hard_thresholds': cfg.get('hard_thresholds', {}),
        'list_bonuses': cfg.get('list_bonuses', {'NWL': 0, 'CSW_ONLY': 1, 'AW': 2}),
        'is_jeffb': current_user == 'jeffb'
    })

@app.route('/api/mods/tally-divisions/toggle', methods=['POST'])
@login_required
def toggle_tally_divisions():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can toggle this switch.'}), 403
    data = request.json or {}
    enabled = bool(data.get('enabled', False))
    import tally_divisions as td
    ok, msg = td.set_tally_config({'use_tally_divisions': enabled}, current_user)
    if not ok:
        return jsonify({'error': msg}), 500
    return jsonify({'success': True, 'use_tally_divisions': enabled, 'message': msg})

@app.route('/api/mods/tally-divisions/thresholds', methods=['POST'])
@login_required
def update_tally_divisions_thresholds():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can adjust division thresholds.'}), 403
    data = request.json or {}
    payload = {}
    if 'hard_thresholds' in data and isinstance(data['hard_thresholds'], dict):
        payload['hard_thresholds'] = data['hard_thresholds']
    if 'list_bonuses' in data and isinstance(data['list_bonuses'], dict):
        payload['list_bonuses'] = data['list_bonuses']
    import tally_divisions as td
    ok, msg = td.set_tally_config(payload, current_user)
    if not ok:
        return jsonify({'error': msg}), 500
    cfg = td.get_tally_config()
    return jsonify({
        'success': True,
        'hard_thresholds': cfg.get('hard_thresholds', {}),
        'list_bonuses': cfg.get('list_bonuses', {'NWL': 0, 'CSW_ONLY': 1, 'AW': 2}),
        'message': msg
    })

@app.route('/api/mods/tally-divisions/list-bonuses', methods=['POST'])
@login_required
def update_tally_divisions_list_bonuses():
    current_user = (session.get('username') or '').strip().lower()
    if current_user != 'jeffb':
        return jsonify({'error': 'Unauthorized: Only jeffb can adjust word list bonus points.'}), 403
    data = request.json or {}
    bonuses = data.get('list_bonuses', {})
    import tally_divisions as td
    ok, msg = td.set_tally_config({'list_bonuses': bonuses}, current_user)
    if not ok:
        return jsonify({'error': msg}), 500
    return jsonify({'success': True, 'list_bonuses': td.get_list_bonuses(), 'message': msg})

@app.route('/api/mods/tally-divisions/examples', methods=['GET'])
@login_required
def get_tally_divisions_examples():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    import tally_divisions as td
    try:
        dict_name = request.args.get('dict', 'ALL')
        examples = td.get_division_examples(dict_name)
        return jsonify({'success': True, 'examples': examples})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# --- FORUM THREAD PRUNING & MAINTENANCE ---

@app.route('/api/mods/forum/threads_status', methods=['GET'])
@login_required
def get_forum_threads_status():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    limit = request.args.get('limit', 300, type=int)
    if not limit or limit < 1:
        limit = 300
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        categories = conn.execute('SELECT id, name, description FROM forum_categories ORDER BY id ASC').fetchall()
        result = []
        total_threads = 0
        total_prunable = 0
        for cat in categories:
            cat_id = cat['id']
            cat_name = cat['name']
            count = conn.execute('SELECT COUNT(*) FROM forum_posts WHERE category_id = ?', (cat_id,)).fetchone()[0]
            prunable = max(0, count - limit)
            total_threads += count
            total_prunable += prunable
            result.append({
                'category_id': cat_id,
                'category_name': cat_name,
                'thread_count': count,
                'prunable_count': prunable,
                'keep_count': min(count, limit)
            })
        return jsonify({
            'success': True,
            'categories': result,
            'total_threads': total_threads,
            'total_prunable': total_prunable,
            'max_threads_per_category': limit
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/mods/forum/prune_threads', methods=['POST'])
@login_required
def prune_forum_threads():
    if not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    data = request.get_json(silent=True) or {}
    default_limit = data.get('limit', 300)
    try:
        default_limit = int(default_limit)
    except (ValueError, TypeError):
        default_limit = 300
    if default_limit < 1:
        default_limit = 300

    raw_cat_ids = data.get('category_ids')
    selected_cat_ids = None
    if raw_cat_ids is not None:
        selected_cat_ids = set()
        for cid in raw_cat_ids:
            try:
                selected_cat_ids.add(int(cid))
            except (ValueError, TypeError):
                pass

    cat_limits = {}
    raw_limits = data.get('category_limits', {})
    if isinstance(raw_limits, dict):
        for k, v in raw_limits.items():
            try:
                cid = int(k)
                lim = int(v)
                if lim >= 1:
                    cat_limits[cid] = lim
            except (ValueError, TypeError):
                pass

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        categories = conn.execute('SELECT id, name FROM forum_categories ORDER BY id ASC').fetchall()
        total_pruned = 0
        category_results = []
        
        for cat_id, cat_name in categories:
            # If specific categories were selected, only affect those categories!
            if selected_cat_ids is not None and cat_id not in selected_cat_ids:
                continue

            limit = cat_limits.get(cat_id, default_limit)

            # Query all posts in category ordered by:
            # 1. is_pinned DESC (preserve pinned threads)
            # 2. last_activity DESC (most recent comment timestamp or post timestamp)
            # 3. p.id DESC
            posts = conn.execute('''
                SELECT p.id
                FROM forum_posts p
                WHERE p.category_id = ?
                ORDER BY COALESCE(p.is_pinned, 0) DESC,
                         COALESCE((SELECT MAX(timestamp) FROM forum_comments WHERE post_id = p.id), p.timestamp) DESC,
                         p.id DESC
            ''', (cat_id,)).fetchall()
            
            post_count = len(posts)
            if post_count > limit:
                prune_ids = [row[0] for row in posts[limit:]]
                pruned_this_cat = len(prune_ids)
                
                # Delete associated records in chunks of 500
                chunk_size = 500
                for i in range(0, len(prune_ids), chunk_size):
                    chunk = prune_ids[i:i + chunk_size]
                    placeholders = ','.join('?' for _ in chunk)
                    conn.execute(f'DELETE FROM forum_responders WHERE post_id IN ({placeholders})', chunk)
                    conn.execute(f'DELETE FROM forum_reactions WHERE post_id IN ({placeholders})', chunk)
                    conn.execute(f'DELETE FROM forum_thread_bookmarks WHERE post_id IN ({placeholders})', chunk)
                    conn.execute(f'DELETE FROM forum_comments WHERE post_id IN ({placeholders})', chunk)
                    conn.execute(f'DELETE FROM forum_posts WHERE id IN ({placeholders})', chunk)
                
                conn.commit()
                total_pruned += pruned_this_cat
                category_results.append({
                    'category_id': cat_id,
                    'category_name': cat_name,
                    'before_count': post_count,
                    'pruned_count': pruned_this_cat,
                    'after_count': limit,
                    'limit': limit
                })
            else:
                category_results.append({
                    'category_id': cat_id,
                    'category_name': cat_name,
                    'before_count': post_count,
                    'pruned_count': 0,
                    'after_count': post_count,
                    'limit': limit
                })
                
        if selected_cat_ids is not None:
            scope_desc = f"{len(category_results)} selected categories"
        else:
            scope_desc = f"{len(category_results)} categories"

        if total_pruned > 0:
            msg = f"Pruning complete. {total_pruned} threads pruned across {scope_desc}."
        else:
            msg = f"No threads pruned. All {scope_desc} are already within their specified thread limits."

        return jsonify({
            'success': True,
            'total_pruned': total_pruned,
            'max_threads_per_category': default_limit,
            'categories': category_results,
            'message': msg
        })
    except Exception as e:
        conn.rollback()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


# --- AUTH ROUTES ---

DEFINITIONS_CACHE = None
PRONUNCIATIONS_CACHE = None
ADDED_WORDS_CACHE = None

def normalize_24h_room_key(room_id, board_dimensions=None):
    if board_dimensions and board_dimensions != 'all':
        return f"24h_{board_dimensions}"
    s = str(room_id or '').lower()
    for dim in ['4x4', '4x6', '5x7', '6x8', '3x3x3', '2x2x2', '3x3']:
        if dim in s:
            return f"24h_{dim}"
    if s.startswith('24h_'):
        return s
    return f"24h_{s}"

# Initialize database
def init_db():
    conn = get_db_connection(DB_PATH, timeout=60.0)
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            rating INTEGER DEFAULT 1200,
            games_played INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS user_ratings (
            user_id INTEGER,
            config_key TEXT,
            rating INTEGER DEFAULT 1200,
            PRIMARY KEY (user_id, config_key),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS user_settings (
            user_id INTEGER,
            setting_key TEXT,
            setting_value TEXT,
            PRIMARY KEY (user_id, setting_key),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS daily_score_sums (
            user_id INTEGER NOT NULL,
            room_id TEXT NOT NULL DEFAULT '24h_4x4',
            score_sum INTEGER NOT NULL,
            PRIMARY KEY (user_id, room_id),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS wiktionary_definitions (
            word TEXT PRIMARY KEY,
            definition TEXT
        );
        CREATE TABLE IF NOT EXISTS ip_bans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ip_address TEXT UNIQUE NOT NULL,
            banned_username TEXT,
            banned_by TEXT,
            reason TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS rating_adjustments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            admin_username TEXT NOT NULL,
            delta INTEGER NOT NULL,
            configs_json TEXT NOT NULL,
            users_affected INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS constant_config_policies (
            config_key TEXT PRIMARY KEY,
            unrated_placement_enabled INTEGER DEFAULT 0,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_by TEXT
        );
        CREATE TABLE IF NOT EXISTS daily_user_logins (
            date_str TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            is_guest INTEGER NOT NULL DEFAULT 0,
            username TEXT,
            last_seen REAL,
            PRIMARY KEY (date_str, user_id)
        );
        CREATE TABLE IF NOT EXISTS constant_config_daily_players (
            date_str TEXT NOT NULL,
            config_key TEXT NOT NULL,
            player_ident TEXT NOT NULL,
            PRIMARY KEY (date_str, config_key, player_ident)
        );
    ''')
    conn.execute("CREATE INDEX IF NOT EXISTS idx_daily_logins_date ON daily_user_logins(date_str)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_const_cfg_daily_date ON constant_config_daily_players(date_str)")
    conn.commit()

    # MIGRATION: Ensure user_ratings columns exist for unrated placement
    for col_sql in [
        'ALTER TABLE user_ratings ADD COLUMN games_played INTEGER DEFAULT 0',
        'ALTER TABLE user_ratings ADD COLUMN is_unrated INTEGER DEFAULT 0',
        'ALTER TABLE user_ratings ADD COLUMN provisional_rating REAL DEFAULT 1200.0',
        'ALTER TABLE user_ratings ADD COLUMN provisional_games INTEGER DEFAULT 0',
        'ALTER TABLE user_ratings ADD COLUMN provisional_ratings_sum REAL DEFAULT 0.0'
    ]:
        try:
            conn.execute(col_sql)
            conn.commit()
        except sqlite3.OperationalError:
            pass
    
    # MIGRATION: Upgrade daily_score_sums table to include room_id composite key if needed
    try:
        table_info = conn.execute("PRAGMA table_info(daily_score_sums)").fetchall()
        column_names = [col[1] for col in table_info]
        if 'room_id' not in column_names:
            conn.execute('''
                CREATE TABLE daily_score_sums_new (
                    user_id INTEGER NOT NULL,
                    room_id TEXT NOT NULL DEFAULT '24h_4x4',
                    score_sum INTEGER NOT NULL,
                    PRIMARY KEY (user_id, room_id),
                    FOREIGN KEY(user_id) REFERENCES users(id)
                )
            ''')
            conn.execute('''
                INSERT INTO daily_score_sums_new (user_id, room_id, score_sum)
                SELECT user_id, '24h_4x4', score_sum FROM daily_score_sums
            ''')
            conn.execute('DROP TABLE daily_score_sums')
            conn.execute('ALTER TABLE daily_score_sums_new RENAME TO daily_score_sums')
            conn.commit()
            print("Migrated DB: Upgraded daily_score_sums table to include room_id composite key")
    except Exception as e:
        print(f"Migration check for daily_score_sums info: {e}")

    # MIGRATION: Consolidate legacy daily_score_sums keys to canonical formats
    try:
        table_info = conn.execute("PRAGMA table_info(daily_score_sums)").fetchall()
        column_names = [col[1] for col in table_info]
        if 'room_id' in column_names:
            rows = conn.execute("SELECT user_id, room_id, score_sum FROM daily_score_sums").fetchall()
            consolidated = {}
            needs_migration = False
            for r in rows:
                uid, rid, ssum = r[0], r[1], r[2]
                can_id = normalize_24h_room_key(rid)
                if can_id != rid:
                    needs_migration = True
                key = (uid, can_id)
                consolidated[key] = consolidated.get(key, 0) + (ssum or 0)
            
            if needs_migration:
                conn.execute("DELETE FROM daily_score_sums")
                for (uid, can_id), total_s in consolidated.items():
                    if total_s > 0:
                        conn.execute("INSERT INTO daily_score_sums (user_id, room_id, score_sum) VALUES (?, ?, ?)", (uid, can_id, total_s))
                conn.commit()
                print(f"[init_db] Consolidated legacy daily_score_sums keys into {len(consolidated)} canonical records.")
    except Exception as e:
        print(f"[init_db] Migration error for daily_score_sums consolidation: {e}")

    conn.commit()
    
    # MIGRATION: Ensure games_played column exists
    try:
        conn.execute('ALTER TABLE users ADD COLUMN games_played INTEGER DEFAULT 0')
        conn.commit()
        print("Migrated DB: Added games_played column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists

    # MIGRATION: Ensure total_points column exists
    try:
        conn.execute('ALTER TABLE users ADD COLUMN total_points INTEGER DEFAULT 0')
        conn.commit()
        print("Migrated DB: Added total_points column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists
        
    # MIGRATION: Ensure wins column exists
    try:
        conn.execute('ALTER TABLE users ADD COLUMN wins INTEGER DEFAULT 0')
        conn.commit()
        print("Migrated DB: Added wins column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists

    # MIGRATION: Ensure email column exists
    try:
        conn.execute('ALTER TABLE users ADD COLUMN email TEXT')
        conn.commit()
        print("Migrated DB: Added email column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists

    # MIGRATION: Fix any existing 0 ratings for registered users
    # Users who previously joined might have 0 rating due to bug
    # We update them to 1200 (Default)
    try:
        # Update user_ratings and users where rating is 0 and user is registered (user_id > 0)
        conn.execute('UPDATE user_ratings SET rating = 1200 WHERE rating = 0 AND user_id > 0')
        conn.execute('UPDATE users SET rating = 1200 WHERE rating = 0 AND id > 0')
        changes = conn.total_changes
        if changes > 0:
            print(f"Migrated DB: Updated {changes} user ratings from 0 to 1200")
            conn.commit()
    except Exception as e:
        print(f"Migration Error (Rating Fix): {e}")

    # MIGRATION: Sync user_ratings.games_played to multiplayer round_history and recompute users.rating (> 100 multiplayer rounds)
    try:
        conn.execute('''
            UPDATE user_ratings
            SET games_played = (
                SELECT COUNT(*)
                FROM round_history rh
                WHERE rh.user_id = user_ratings.user_id
                  AND (LOWER(rh.game_type) || '|' || LOWER(rh.board_dimensions) || '|' || rh.round_duration) = LOWER(user_ratings.config_key)
                  AND (rh.round_duration IS NULL OR rh.round_duration < 7200)
                  AND (rh.game_type IS NULL OR (LOWER(rh.game_type) != 'subanagrams' AND LOWER(rh.game_type) != '24h'))
                  AND COALESCE(rh.total_score, 0) > 0
                  AND (
                      SELECT COUNT(*)
                      FROM round_history rh2
                      WHERE rh2.room_id = rh.room_id
                        AND rh2.round_number = rh.round_number
                        AND rh2.timestamp = rh.timestamp
                  ) >= 2
            )
        ''')
        for (uid_row,) in conn.execute('SELECT id FROM users WHERE id > 0').fetchall():
            recompute_global_user_rating(conn, uid_row)
        conn.commit()
    except Exception as e:
        print(f"Migration Error (Global Rating Average): {e}")

    # MIGRATION: Add avatar_url column
    try:
        conn.execute('ALTER TABLE users ADD COLUMN avatar_url TEXT')
        conn.commit()
        print("Migrated DB: Added avatar_url column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists
    # MIGRATION: Add country_flag column
    try:
        conn.execute('ALTER TABLE users ADD COLUMN country_flag TEXT')
        conn.commit()
        print("Migrated DB: Added country_flag column to users")
    except sqlite3.OperationalError:
        pass # Column likely exists

    # MIGRATION: Add profile detail columns
    columns = [
        ('full_name', 'TEXT'),
        ('age', 'TEXT'),
        ('gender', 'TEXT'),
        ('location', 'TEXT'),
        ('quote', 'TEXT'),
        ('description', 'TEXT'),
        ('proof_url', 'TEXT'),
        ('timezone', "TEXT DEFAULT 'auto'")
    ]
    for col_name, col_type in columns:
        try:
            conn.execute(f'ALTER TABLE users ADD COLUMN {col_name} {col_type}')
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # MIGRATION: Add auth_token column for persistent PWA logins
    try:
        conn.execute('ALTER TABLE users ADD COLUMN auth_token TEXT')
        conn.commit()
        print("Migrated DB: Added auth_token column to users")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add email verification columns
    try:
        conn.execute('ALTER TABLE users ADD COLUMN is_verified INTEGER DEFAULT 1')
        conn.commit()
        print("Migrated DB: Added is_verified column to users")
    except sqlite3.OperationalError:
        pass

    try:
        conn.execute('ALTER TABLE users ADD COLUMN verification_code TEXT')
        conn.commit()
        print("Migrated DB: Added verification_code column to users")
    except sqlite3.OperationalError:
        pass

    try:
        conn.execute('ALTER TABLE users ADD COLUMN verification_expires_at REAL')
        conn.commit()
        print("Migrated DB: Added verification_expires_at column to users")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add last_visited column for tracking user activity
    try:
        conn.execute('ALTER TABLE users ADD COLUMN last_visited DATETIME')
        conn.commit()
        print("Migrated DB: Added last_visited column to users")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add registration_ip and last_ip columns for IP tracking and ban enforcement
    try:
        conn.execute('ALTER TABLE users ADD COLUMN registration_ip TEXT')
        conn.commit()
        print("Migrated DB: Added registration_ip column to users")
    except sqlite3.OperationalError:
        pass

    try:
        conn.execute('ALTER TABLE users ADD COLUMN last_ip TEXT')
        conn.commit()
        print("Migrated DB: Added last_ip column to users")
    except sqlite3.OperationalError:
        pass

    # TOURNAMENTS TABLES
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS tournaments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT DEFAULT 'signup', -- signup, active, completed
            start_date REAL, -- timestamp
            parameters TEXT, -- JSON spinner params
            current_round INTEGER DEFAULT 0,
            created_at REAL,
            completed_at REAL
        );
        
        CREATE TABLE IF NOT EXISTS tournament_participants (
            tournament_id INTEGER,
            user_id INTEGER,
            status TEXT DEFAULT 'active', -- active, eliminated
            final_rank INTEGER,
            joined_at REAL,
            PRIMARY KEY (tournament_id, user_id),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        
        CREATE TABLE IF NOT EXISTS tournament_rounds (
            tournament_id INTEGER,
            round_number INTEGER,
            start_time REAL,
            end_time REAL,
            board_data TEXT, -- JSON of board
            PRIMARY KEY (tournament_id, round_number)
        );

        CREATE TABLE IF NOT EXISTS tournament_scores (
            tournament_id INTEGER,
            round_number INTEGER,
            user_id INTEGER,
            score INTEGER DEFAULT 0,
            submitted_words TEXT, -- JSON
            submitted_at REAL,
            PRIMARY KEY (tournament_id, round_number, user_id)
        );

        CREATE TABLE IF NOT EXISTS tournament_matchups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tournament_id INTEGER,
            round_number INTEGER,
            user1_id INTEGER,
            user2_id INTEGER,
            winner_id INTEGER,
            created_at REAL
        );

        CREATE TABLE IF NOT EXISTS site_config (
            config_key TEXT PRIMARY KEY,
            config_value TEXT
        );

        CREATE TABLE IF NOT EXISTS donations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            donor_name TEXT,
            amount REAL,
            is_anonymous INTEGER DEFAULT 0,
            status TEXT DEFAULT 'pending', -- pending, confirmed
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
    ''')
    conn.commit()

    # MIGRATION: Add round_start_time to tournament_scores
    try:
        conn.execute('ALTER TABLE tournament_scores ADD COLUMN round_start_time REAL')
        conn.commit()
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add skill metrics to users table
    try:
        conn.execute('ALTER TABLE users ADD COLUMN max_pe REAL DEFAULT 0.0')
        conn.execute('ALTER TABLE users ADD COLUMN avg_pe REAL DEFAULT 0.0')
        conn.execute('ALTER TABLE users ADD COLUMN pe_count INTEGER DEFAULT 0')
        conn.commit()
        print("Migrated DB: Added PE columns to users")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add created_at to users
    try:
        conn.execute('ALTER TABLE users ADD COLUMN created_at DATETIME DEFAULT CURRENT_TIMESTAMP')
        conn.commit()
        print("Migrated DB: Added created_at column to users")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add timeout columns to users table
    for col_def in [
        ('timeout_until', 'DATETIME'),
        ('timeout_offense_count', 'INTEGER DEFAULT 0'),
        ('last_timeout_at', 'DATETIME'),
        ('timeout_reason', 'TEXT')
    ]:
        try:
            conn.execute(f'ALTER TABLE users ADD COLUMN {col_def[0]} {col_def[1]}')
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # MIGRATION: Add ip_timeouts table
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS ip_timeouts (
                ip_address TEXT PRIMARY KEY,
                timeout_until DATETIME NOT NULL,
                timeout_offense_count INTEGER DEFAULT 1,
                last_timeout_at DATETIME NOT NULL,
                timeout_reason TEXT
            )
        ''')
        conn.commit()
    except Exception as e:
        print(f"[init_db] Error creating ip_timeouts table: {e}")

    # MIGRATION: Add user_rating to round_history
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN user_rating INTEGER DEFAULT 1200')
        conn.commit()
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add performance_ratio to round_history
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN performance_ratio REAL DEFAULT 0.0')
        conn.commit()
        print("Migrated DB: Added performance_ratio column to round_history")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add best_word, best_word_score, board_dimensions to round_history
    # MIGRATION: Add best_word
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN best_word TEXT')
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add best_word_score
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN best_word_score INTEGER DEFAULT 0')
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add board_dimensions
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN board_dimensions TEXT')
        conn.commit()
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Add round_history table
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS round_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                room_id TEXT NOT NULL,
                game_type TEXT NOT NULL,
                round_number INTEGER NOT NULL,
                board_json TEXT NOT NULL,
                words_json TEXT NOT NULL,
                total_score INTEGER NOT NULL,
                round_start_time REAL,
                round_duration INTEGER,
                user_rating INTEGER DEFAULT 1200,
                performance_ratio REAL DEFAULT 0.0,
                best_word TEXT,
                best_word_score INTEGER DEFAULT 0,
                board_dimensions TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_round_history_user ON round_history(user_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_round_history_room ON round_history(room_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_round_history_user_ts ON round_history(user_id, timestamp DESC)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_users_username_nocase ON users(username COLLATE NOCASE)')
        conn.commit()
        print("Migrated DB: Added round_history table and performance indexes")
    except Exception as e:
        print(f"Migration Error (round_history): {e}")

    # BACKFILL: Infer board_dimensions from board_json if missing (For Leaderboards All-Time)
    try:
        cursor = conn.execute("SELECT id, board_json FROM round_history WHERE board_dimensions IS NULL")
        rows = cursor.fetchall()
        if rows:
            print(f"Backfilling {len(rows)} round_history records with dimensions...")
            import json # Ensure json is available
            for row in rows:
                try:
                    rid, bjson = row
                    board = json.loads(bjson)
                    if board and len(board) > 0:
                        dims = f"{len(board)}x{len(board[0])}"
                        conn.execute("UPDATE round_history SET board_dimensions = ? WHERE id = ?", (dims, rid))
                except Exception as e:
                    print(f"Error backfilling round {rid}: {e}")
            conn.commit()
            print("Backfill complete.")
    except Exception as e:
        # Table might not exist yet or other error
        pass


    # MIGRATION: Add private_messages table
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS private_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender_id INTEGER NOT NULL,
                receiver_id INTEGER NOT NULL,
                sender_username TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER DEFAULT 0,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(sender_id) REFERENCES users(id),
                FOREIGN KEY(receiver_id) REFERENCES users(id)
            )
        ''')
        conn.commit()
        print("Migrated DB: Added private_messages table")
    except Exception as e:
        print(f"Migration Error (PM table): {e}")

    # MIGRATION: Add friends table
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS friends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                friend_id INTEGER NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, friend_id),
                FOREIGN KEY(user_id) REFERENCES users(id),
                FOREIGN KEY(friend_id) REFERENCES users(id)
            )
        ''')
        conn.commit()
        print("Migrated DB: Added friends table")
    except Exception as e:
        print(f"Migration Error (Friends table): {e}")

    # FORUM: Add tables
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                image_url TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(category_id) REFERENCES forum_categories(id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                image_url TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(post_id) REFERENCES forum_posts(id),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_posts_category ON forum_posts(category_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_comments_post ON forum_comments(post_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_posts_user ON forum_posts(user_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_comments_user ON forum_comments(user_id)')
        
        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_thread_bookmarks (
                user_id INTEGER NOT NULL,
                post_id INTEGER NOT NULL,
                target_post_number INTEGER NOT NULL,
                target_comment_id INTEGER,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, post_id),
                FOREIGN KEY(user_id) REFERENCES users(id),
                FOREIGN KEY(post_id) REFERENCES forum_posts(id) ON DELETE CASCADE
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_bookmarks_user ON forum_thread_bookmarks(user_id)')

        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                post_id INTEGER NOT NULL,
                comment_id INTEGER DEFAULT 0,
                reaction_type TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (user_id, post_id, comment_id),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(post_id) REFERENCES forum_posts(id) ON DELETE CASCADE
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_reactions_post ON forum_reactions(post_id, comment_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_reactions_user ON forum_reactions(user_id)')
        
        # Initialize categories if they don't exist
        suggestions_desc = "Share your ideas for improving Morpheme! You can like 👍 or dislike 👎 suggestions and replies to show how favorable an idea is. A decision of the mods will be made based on the level of its popularity, and favorable features may be added in the future."
        categories = [
            ("General", "General discussion about Morpheme."),
            ("Tips, Tricks, and Strategies", "Share your best gameplay advice."),
            ("Screenshots/Recordings", "Show off your high scores and cool boards."),
            ("Introduce Yourself", "New here? Say hello!"),
            ("News", "Official news and updates from the developers."),
            ("Suggestions/Ideas", suggestions_desc),
            ("Questions", "Ask questions about gameplay, rules, features, or anything Morpheme."),
            ("Complaints", "Voice your feedback, grievances, or criticisms."),
            ("Bugs/Errors", "Report bugs or technical issues encountered.")
        ]
        for name, desc in categories:
            conn.execute('INSERT OR IGNORE INTO forum_categories (name, description) VALUES (?, ?)', (name, desc))
        try:
            conn.execute("UPDATE forum_categories SET description = ? WHERE name = 'Suggestions/Ideas'", (suggestions_desc,))
        except Exception:
            pass
        
        # MIGRATION: Ensure Screenshots category is renamed to Screenshots/Recordings
        try:
            conn.execute("UPDATE forum_categories SET name = 'Screenshots/Recordings' WHERE name = 'Screenshots'")
            conn.execute("UPDATE forum_responders SET category_name = 'Screenshots/Recordings' WHERE category_name = 'Screenshots'")
        except Exception:
            pass

        # MIGRATION: Ensure Suggestions category is renamed to Suggestions/Ideas and clean up duplicates
        try:
            conn.execute("UPDATE forum_posts SET category_id = (SELECT id FROM forum_categories WHERE name = 'Suggestions/Ideas' LIMIT 1) WHERE category_id = (SELECT id FROM forum_categories WHERE name = 'Suggestions' LIMIT 1)")
            conn.execute("DELETE FROM forum_categories WHERE name = 'Suggestions'")
        except Exception:
            pass
        try:
            conn.execute("UPDATE forum_categories SET name = 'Suggestions/Ideas' WHERE name = 'Suggestions'")
        except Exception:
            pass
        conn.execute('''
            CREATE TABLE IF NOT EXISTS forum_responders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient_id INTEGER NOT NULL,
                responder_id INTEGER NOT NULL,
                post_id INTEGER NOT NULL,
                comment_id INTEGER,
                category_id INTEGER NOT NULL,
                category_name TEXT NOT NULL,
                post_number INTEGER NOT NULL,
                recipient_username TEXT NOT NULL,
                responder_username TEXT NOT NULL,
                content TEXT NOT NULL,
                is_clicked INTEGER DEFAULT 0,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(recipient_id) REFERENCES users(id),
                FOREIGN KEY(responder_id) REFERENCES users(id),
                FOREIGN KEY(post_id) REFERENCES forum_posts(id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_responders_recipient ON forum_responders(recipient_id, timestamp DESC)')
        conn.execute('''
            DELETE FROM forum_responders
            WHERE id NOT IN (
                SELECT fr.id FROM forum_responders fr
                WHERE (
                    SELECT COUNT(*) FROM forum_responders fr2
                    WHERE fr2.recipient_id = fr.recipient_id
                      AND (fr2.timestamp > fr.timestamp OR (fr2.timestamp = fr.timestamp AND fr2.id > fr.id))
                ) < 100
            )
        ''')

        # MIGRATION: Ensure forum_posts and forum_comments have post_number column
        try:
            conn.execute('ALTER TABLE forum_posts ADD COLUMN post_number INTEGER')
        except Exception:
            pass
        try:
            conn.execute('ALTER TABLE forum_comments ADD COLUMN post_number INTEGER')
        except Exception:
            pass
        try:
            conn.execute('ALTER TABLE forum_posts ADD COLUMN is_pinned INTEGER DEFAULT 0')
        except Exception:
            pass
        conn.execute('CREATE INDEX IF NOT EXISTS idx_forum_posts_pinned ON forum_posts(category_id, is_pinned DESC)')

        # MIGRATION: Ensure users table has total_forum_posts column for permanent lifetime count
        try:
            conn.execute('ALTER TABLE users ADD COLUMN total_forum_posts INTEGER DEFAULT 0')
        except Exception:
            pass

        # MIGRATION: Ensure users table has input method statistics columns
        for col_name in ['input_mouse_count', 'input_keyboard_count', 'input_touch_count']:
            try:
                conn.execute(f'ALTER TABLE users ADD COLUMN {col_name} INTEGER DEFAULT 0')
            except Exception:
                pass

        try:
            conn.execute('ALTER TABLE round_history ADD COLUMN input_method TEXT')
        except Exception:
            pass
        try:
            conn.execute('''
                UPDATE users 
                SET total_forum_posts = (
                    SELECT (SELECT COUNT(*) FROM forum_posts WHERE user_id = users.id) +
                           (SELECT COUNT(*) FROM forum_comments WHERE user_id = users.id)
                )
                WHERE total_forum_posts IS NULL OR total_forum_posts < (
                    SELECT (SELECT COUNT(*) FROM forum_posts WHERE user_id = users.id) +
                           (SELECT COUNT(*) FROM forum_comments WHERE user_id = users.id)
                )
            ''')
        except Exception as e:
            print(f"[init_db] Error backfilling total_forum_posts: {e}")

        # Backfill post_number for existing posts & comments per category starting at 1 in chronological sequence
        unnum_comments = conn.execute('SELECT COUNT(*) FROM forum_comments WHERE post_number IS NULL OR post_number <= 0').fetchone()[0]
        unnum_posts = conn.execute('SELECT COUNT(*) FROM forum_posts WHERE post_number IS NULL OR post_number <= 0').fetchone()[0]
        if unnum_comments > 0 or unnum_posts > 0:
            # Re-sequence all posts and comments per category in strict chronological order (timestamp ASC, id ASC)
            cats = conn.execute('SELECT id FROM forum_categories').fetchall()
            for (cid,) in cats:
                # Get all items in this category
                items = conn.execute('''
                    SELECT 'post' as type, id, timestamp FROM forum_posts WHERE category_id = ?
                    UNION ALL
                    SELECT 'comment' as type, c.id, c.timestamp FROM forum_comments c JOIN forum_posts p ON c.post_id = p.id WHERE p.category_id = ?
                    ORDER BY timestamp ASC, id ASC
                ''', (cid, cid)).fetchall()
                seq = 1
                for itype, i_id, _ in items:
                    if itype == 'post':
                        conn.execute('UPDATE forum_posts SET post_number = ? WHERE id = ?', (seq, i_id))
                    else:
                        conn.execute('UPDATE forum_comments SET post_number = ? WHERE id = ?', (seq, i_id))
                    seq += 1

        conn.commit()
        print("Migrated DB: Added Forum tables and categories")
    except Exception as e:
        print(f"Migration Error (Forum tables): {e}")

    # Remove any legacy self-reactions on forum posts and comments
    try:
        conn.execute('''
            DELETE FROM forum_reactions
            WHERE comment_id = 0
              AND user_id IN (SELECT user_id FROM forum_posts WHERE forum_posts.id = forum_reactions.post_id)
        ''')
        conn.execute('''
            DELETE FROM forum_reactions
            WHERE comment_id > 0
              AND user_id IN (SELECT user_id FROM forum_comments WHERE forum_comments.id = forum_reactions.comment_id)
        ''')
        conn.commit()
    except Exception as e:
        pass

    # MIGRATION: Add wpm and total_words_avail to round_history
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN wpm REAL DEFAULT 0.0')
        conn.commit()
    except Exception:
        pass
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN total_words_avail INTEGER DEFAULT 0')
        conn.commit()
    except Exception:
        pass

    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN bonus_word TEXT')
        conn.commit()
    except Exception:
        pass

    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN bonus_cell TEXT')
        conn.commit()
    except Exception:
        pass

    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN board_format TEXT DEFAULT "Normal"')
        conn.commit()
    except Exception:
        pass

    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN all_solutions_json TEXT')
        conn.commit()
    except Exception:
        pass
    
    try:
        conn.execute('ALTER TABLE round_history ADD COLUMN all_words_paths TEXT')
        conn.commit()
    except Exception:
        pass

    # MIGRATION: Ensure active_boards columns exist
    for col, col_type in [
        ('bonus_word', 'TEXT'),
        ('bonus_cell_json', 'TEXT'),
        ('board_format', 'TEXT'),
        ('uniqueness', 'REAL'),
        ('word_count_range', 'TEXT'),
        ('active_players_json', 'TEXT')
    ]:
        try:
            conn.execute(f'ALTER TABLE active_boards ADD COLUMN {col} {col_type}')
            conn.commit()
            print(f"Migrated DB: Added {col} column to active_boards")
        except sqlite3.OperationalError:
            pass

    # MIGRATION: Ensure forum_comments has image_url column
    try:
        conn.execute('ALTER TABLE forum_comments ADD COLUMN image_url TEXT')
        conn.commit()
        print("Migrated DB: Added image_url column to forum_comments")
    except sqlite3.OperationalError:
        pass

    # MIGRATION: Force all existing accounts to have the new default board sizes once
    try:
        cursor = conn.execute("SELECT config_value FROM site_config WHERE config_key = 'migration_forced_board_sizes_june_27'")
        row = cursor.fetchone()
        if not row:
            print("[Migration] Forcing new default board sizes for all existing accounts...")
            # Get all user IDs
            users_cursor = conn.execute("SELECT id FROM users")
            user_ids = [r[0] for r in users_cursor.fetchall()]
            
            # Insert or replace the board_sizes setting for every user
            for uid in user_ids:
                conn.execute(
                    "INSERT OR REPLACE INTO user_settings (user_id, setting_key, setting_value) VALUES (?, 'board_sizes', ?)",
                    (uid, '{"4x4":82,"4x6":82,"5x7":65,"6x8":54}')
                )
            
            # Record that this migration has run
            conn.execute("INSERT OR REPLACE INTO site_config (config_key, config_value) VALUES ('migration_forced_board_sizes_june_27', 'done')")
            conn.commit()
            print(f"[Migration] Successfully updated board sizes for {len(user_ids)} users.")
    except Exception as e:
        print(f"[Migration] Error forcing default board sizes: {e}")

    # STARTUP: Backfill used_boards from round_history to ensure all-time deduplication
    # survives PM2 restarts. This is idempotent — INSERT OR IGNORE skips already-tracked boards.
    try:
        rows = conn.execute('SELECT board_json, timestamp FROM round_history').fetchall()
        inserted = 0
        for board_json, ts in rows:
            try:
                import json as _json
                board = _json.loads(board_json)
                # Flatten board to a hash string
                h = ''
                for row2 in board:
                    for cell in row2:
                        if isinstance(cell, str):
                            h += cell
                        elif isinstance(cell, list):
                            for c in cell:
                                h += (c if isinstance(c, str) else '')
                h = h.upper()
                if h.strip():
                    conn.execute('INSERT OR IGNORE INTO used_boards (board_hash, used_at) VALUES (?, ?)', (h, ts or 0))
                    inserted += 1
            except Exception:
                pass
        conn.commit()
        if inserted:
            print(f"[init_db] Backfilled {inserted} board hashes from round_history into used_boards.")
    except Exception as e:
        print(f"[init_db] used_boards backfill error: {e}")

    # MIGRATION: Transfer email jeffbabiak@outlook.com to user jeffb and update moderators
    try:
        conn.execute("UPDATE users SET email = '' WHERE LOWER(email) = 'jeffbabiak@outlook.com' AND LOWER(username) != 'jeffb'")
        conn.execute("UPDATE users SET email = 'jeffbabiak@outlook.com' WHERE LOWER(username) = 'jeffb'")
        conn.execute("CREATE TABLE IF NOT EXISTS moderators (username TEXT PRIMARY KEY, added_at REAL)")
        conn.execute("DELETE FROM moderators WHERE LOWER(username) = 'jeffbabiak'")
        conn.execute("INSERT OR IGNORE INTO moderators (username, added_at) VALUES ('jeffb', 1700000000.0)")
        if os.path.exists(MODS_FILE):
            with open(MODS_FILE, 'r') as f:
                for line in f:
                    m = line.strip().lower()
                    if m and m != 'jeffbabiak':
                        conn.execute("INSERT OR IGNORE INTO moderators (username, added_at) VALUES (?, ?)", (m, 1700000000.0))
        conn.commit()
    except Exception as e:
        print(f"[init_db] Error migrating email and moderators: {e}")

    # MIGRATION: Ensure word_finds table exists and is indexed
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS word_finds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                timestamp DATETIME NOT NULL,
                room_id TEXT,
                round_number INTEGER,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_word_finds_word ON word_finds(word)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_word_finds_user ON word_finds(user_id)')
        try:
            conn.execute('ALTER TABLE word_finds ADD COLUMN round_history_id INTEGER')
        except Exception:
            pass
        conn.execute('CREATE INDEX IF NOT EXISTS idx_word_finds_rh_id ON word_finds(round_history_id)')
        conn.commit()

        # Find Count rules: purge any 24h-room, Solo room, or Guest finds
        try:
            conn.execute("""
                DELETE FROM word_finds
                WHERE room_id LIKE '%24h%' OR room_id LIKE '%86400%' OR room_id LIKE '%solo%'
                   OR user_id IN (SELECT id FROM users WHERE username LIKE 'Guest_%')
            """)
            conn.commit()
        except Exception as purge_err:
            print(f"[init_db] Notice purging 24h/solo/guest word_finds: {purge_err}")

        # MIGRATION: Ensure user_word_tallies table exists and is indexed
        try:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS user_word_tallies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    word TEXT NOT NULL,
                    find_count INTEGER DEFAULT 1,
                    last_found_at DATETIME NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id),
                    UNIQUE(user_id, word)
                )
            ''')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_uwt_user_count ON user_word_tallies(user_id, find_count DESC)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_uwt_word ON user_word_tallies(word)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_uwt_user_word ON user_word_tallies(user_id, word)')
            conn.commit()

            # Pre-seed user_word_tallies from historical word_finds if empty
            uwt_row = conn.execute("SELECT COUNT(*) FROM user_word_tallies").fetchone()
            if uwt_row and uwt_row[0] == 0:
                conn.execute("""
                    INSERT OR IGNORE INTO user_word_tallies (user_id, word, find_count, last_found_at)
                    SELECT wf.user_id, wf.word, COUNT(*), MAX(wf.timestamp)
                    FROM word_finds wf
                    JOIN users u ON wf.user_id = u.id
                    WHERE u.username NOT LIKE 'Guest_%'
                      AND (wf.room_id IS NULL OR (wf.room_id NOT LIKE '%24h%' AND wf.room_id NOT LIKE '%86400%' AND wf.room_id NOT LIKE '%solo%'))
                    GROUP BY wf.user_id, wf.word
                """)
                conn.commit()
        except Exception as uwt_init_err:
            print(f"[init_db] Error migrating user_word_tallies: {uwt_init_err}")

        # Link historical round_history records accurately where available
        try:
            # 1. Clear round_history_id if pointing to a round that does NOT contain the word
            conn.execute('''
                UPDATE word_finds
                SET round_history_id = NULL
                WHERE round_history_id IS NOT NULL
                  AND round_history_id NOT IN (
                      SELECT rh.id FROM round_history rh
                      WHERE rh.words_json LIKE '%' || word_finds.word || '%'
                  )
            ''')
            conn.commit()

            # 2. For unlinked word_finds rows, find matching round_history
            unlinked_rows = conn.execute('''
                SELECT wf.id, wf.user_id, wf.room_id, wf.round_number, wf.word
                FROM word_finds wf
                WHERE wf.round_history_id IS NULL
            ''').fetchall()
            if unlinked_rows:
                updates = []
                for wf_id, uid, rid, rnum, w_term in unlinked_rows:
                    m = conn.execute('''
                        SELECT id FROM round_history
                        WHERE user_id = ? AND room_id = ? AND round_number = ? AND words_json LIKE ?
                        ORDER BY id DESC LIMIT 1
                    ''', (uid, rid, rnum, f'%"{w_term}"%')).fetchone()
                    if m:
                        updates.append((m[0], wf_id))
                if updates:
                    conn.executemany('UPDATE word_finds SET round_history_id = ? WHERE id = ?', updates)
                    conn.commit()
        except Exception as rh_link_err:
            print(f"[init_db] Notice linking round_history to word_finds: {rh_link_err}")

        # Automatic comprehensive backfill of historical words if word_finds is sparse
        total_wf = conn.execute("SELECT COUNT(*) FROM word_finds").fetchone()[0]
        if total_wf < 1000:
            try:
                from scratch.backfill_all_word_finds import run_backfill
                run_backfill(os.path.dirname(os.path.abspath(__file__)))
            except Exception as bf_e:
                print(f"[init_db] Word finds backfill notice: {bf_e}")
    except Exception as e:
        print(f"[init_db] Error migrating word_finds: {e}")

    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except Exception:
        pass
    conn.close()

init_db()
init_db_indexes()
try:
    import tally_divisions as td
    td.sync_word_stats_from_db(DB_PATH)
except Exception as e:
    print(f"[init_db] Tally divisions sync error: {e}")
reload_banned_ips()
reload_ip_timeouts()

# Configuration for Uploads
UPLOAD_FOLDER = os.path.join(app.root_path, 'static/uploads/avatars')
FORUM_UPLOAD_FOLDER = os.path.join(app.root_path, 'static/uploads/forum')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp', 'jfif', 'heic', 'avif'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['FORUM_UPLOAD_FOLDER'] = FORUM_UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB Limit

# Ensure upload directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FORUM_UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ... (rest of file) ...

def get_user_chat_setting(user_id=None):
    if 'game_room_chat' in session:
        return bool(session['game_room_chat'])
    if user_id and not session.get('is_guest'):
        try:
            with sqlite3.connect(DB_PATH, timeout=10) as conn:
                row = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'game_room_chat'", (user_id,)).fetchone()
                if row:
                    val_bool = (str(row[0]).lower() in ['true', '1'])
                    session['game_room_chat'] = val_bool
                    return val_bool
        except Exception:
            pass
    return True

# Settings Endpoints
@app.route('/api/save_setting', methods=['POST'])
@app.route('/api/settings/update', methods=['POST'])
def update_setting():
    data = request.get_json() or {}
    key = data.get('key')
    value = data.get('value')
    
    if not key or value is None:
        return jsonify({'error': 'Missing key or value'}), 400

    if key == 'lobby_guide_dismissed':
        session['lobby_guide_dismissed'] = str(value)
        session.modified = True

    if key == 'game_room_chat':
        val_bool = (str(value).lower() in ['true', '1'])
        session['game_room_chat'] = val_bool
        session.modified = True
        uid = session.get('user_id')
        if uid and 'room_manager' in globals():
            try:
                for room in list(room_manager.rooms.values()):
                    p = room.get_player(uid)
                    if p:
                        p.game_room_chat = val_bool
            except Exception:
                pass

    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'success': True})
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            INSERT INTO user_settings (user_id, setting_key, setting_value)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, setting_key) 
            DO UPDATE SET setting_value=excluded.setting_value
        ''', (session['user_id'], key, str(value)))
        if key == 'timezone':
            conn.execute('UPDATE users SET timezone = ? WHERE id = ?', (str(value), session['user_id']))
            invalidate_profile_cache(session.get('username'))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/settings', methods=['GET'])
def get_settings():
    settings = {}
    if 'user_id' in session:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.execute('SELECT setting_key, setting_value FROM user_settings WHERE user_id = ?', (session['user_id'],))
        rows = cursor.fetchall()
        settings = {row[0]: row[1] for row in rows}
        if 'timezone' not in settings:
            u_row = conn.execute('SELECT timezone FROM users WHERE id = ?', (session['user_id'],)).fetchone()
            if u_row and u_row[0]:
                settings['timezone'] = u_row[0]
        conn.close()

    if 'lobby_guide_dismissed' in session and 'lobby_guide_dismissed' not in settings:
        settings['lobby_guide_dismissed'] = session['lobby_guide_dismissed']

    return jsonify({'settings': settings})

@app.route('/api/stats/user_count', methods=['GET'])
def get_user_count():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cursor = conn.execute("SELECT COUNT(*) FROM users WHERE username NOT LIKE 'Guest_%'") 
        count = cursor.fetchone()[0]
        online_count = room_manager.get_online_count() if 'room_manager' in globals() else 0
        unique_users_today, unique_guests_today = get_daily_login_counts()
        return jsonify({
            'count': count,
            'registered_users': count,
            'online_count': online_count,
            'unique_users_today': unique_users_today,
            'unique_guests_today': unique_guests_today
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()
@app.route('/api/stats/dictionary', methods=['GET'])
def get_dictionary_stats():
    from word_validator import word_validator
    word_validator.ensure_csw_loaded()
    
    # Return pure counts for standard Scrabble lexicons (NWL/CSW)
    # without unioning the supplementary 16+ list, keeping them strictly separated.
    # Take a safe local list copy of sets to prevent RuntimeError due to multi-threaded modification
    try:
        nwl_words = list(word_validator.nwl_words)
    except RuntimeError:
        nwl_words = list(word_validator.nwl_words)
        
    try:
        csw_words = list(word_validator.csw_words)
    except RuntimeError:
        csw_words = list(word_validator.csw_words)
        
    try:
        aw_words = list(word_validator.added_words)
    except RuntimeError:
        aw_words = list(word_validator.added_words)
        
    try:
        long_words = list(word_validator.long_words)
    except RuntimeError:
        long_words = list(word_validator.long_words)
    
    def get_dist(w_set):
        dist = {str(i): 0 for i in range(2, 16)}
        dist["16+"] = 0
        for w in w_set:
            l = len(w)
            if l < 2: continue
            elif l >= 16: dist["16+"] += 1
            else: dist[str(l)] += 1
        return dist

    return jsonify({
        'nwl_total': len(nwl_words),
        'csw_total': len(csw_words),
        'aw_total': len(aw_words),
        'long_total': len(long_words),
        'nwl_dist': get_dist(nwl_words),
        'csw_dist': get_dist(csw_words),
        'aw_dist': get_dist(aw_words),
        'long_dist': get_dist(long_words)
    })

_WORD_FINDS_CACHE = {}

def _get_word_finds(word):
    word = word.strip().upper()
    if not word:
        return []
        
    global _WORD_FINDS_CACHE
    import time
    now = time.time()
    cached = _WORD_FINDS_CACHE.get(word)
    if cached and (now - cached[0] < 5.0):
        return cached[1]
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    finds = []
    try:
        # 0. Query persistent word_finds table (survives round pruning)
        try:
            wf_cursor = conn.execute("""
                SELECT wf.timestamp, u.username, u.country_flag, wf.room_id, wf.round_number,
                       CASE WHEN rh.words_json LIKE '%' || wf.word || '%' THEN wf.round_history_id ELSE NULL END AS game_id
                FROM word_finds wf
                JOIN users u ON wf.user_id = u.id
                LEFT JOIN round_history rh ON wf.round_history_id = rh.id
                WHERE wf.word = ?
                  AND u.username NOT LIKE 'Guest_%'
                  AND (wf.room_id IS NULL OR (wf.room_id NOT LIKE '%24h%' AND wf.room_id NOT LIKE '%86400%' AND wf.room_id NOT LIKE '%solo%'))
            """, (word,))
            for row in wf_cursor.fetchall():
                ts_val = row['timestamp']
                if ts_val and isinstance(ts_val, (int, float)):
                    dt = datetime.datetime.fromtimestamp(ts_val, tz=datetime.timezone.utc)
                    iso_ts = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                elif ts_val and isinstance(ts_val, str) and ('T' in ts_val or '-' in ts_val):
                    iso_ts = ts_val if 'Z' in ts_val else format_chicago_to_utc(ts_val)
                else:
                    iso_ts = '2026-01-01T00:00:00Z'
                finds.append({
                    'username': row['username'],
                    'country_flag': row['country_flag'],
                    'timestamp': iso_ts,
                    'room_id': row['room_id'],
                    'round_number': row['round_number'],
                    'game_id': row['game_id']
                })
        except Exception as wf_err:
            pass

        # 1. Query round_history (Excluding 24h rooms, Solo rooms, and Multiplayer Subanagrams)
        cursor = conn.execute("""
            SELECT rh.id AS game_id, rh.timestamp, u.username, u.country_flag, rh.words_json, rh.room_id, rh.round_number
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE rh.words_json LIKE ?
              AND u.username NOT LIKE 'Guest_%'
              AND (rh.round_duration IS NULL OR rh.round_duration < 7200)
              AND (rh.game_type IS NULL OR (rh.game_type != 'subanagrams' AND rh.game_type != '24h' AND rh.game_type != 'solo_accumulative' AND rh.game_type NOT LIKE 'solo%'))
              AND (rh.room_id IS NULL OR (rh.room_id NOT LIKE '%24h%' AND rh.room_id NOT LIKE '%86400%' AND rh.room_id NOT LIKE '%solo%'))
        """, (f'%"{word}"%',))
        
        for row in cursor.fetchall():
            try:
                words = json.loads(row['words_json']) if row['words_json'] else []
                if isinstance(words, list):
                    for w_obj in words:
                        if isinstance(w_obj, dict) and (w_obj.get('is_penalty') or w_obj.get('points', 0) <= 0):
                            continue
                        w_str = w_obj.get('word', '') if isinstance(w_obj, dict) else str(w_obj)
                        if w_str.upper() == word:
                            ts_val = (w_obj.get('timestamp') if isinstance(w_obj, dict) else None)
                            if ts_val and isinstance(ts_val, (int, float)):
                                dt = datetime.datetime.fromtimestamp(ts_val, tz=datetime.timezone.utc)
                                iso_ts = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                            elif ts_val and isinstance(ts_val, str) and ('T' in ts_val or '-' in ts_val):
                                iso_ts = ts_val
                            else:
                                iso_ts = format_chicago_to_utc(row['timestamp'])
                            
                            finds.append({
                                'username': row['username'],
                                'country_flag': row['country_flag'],
                                'timestamp': iso_ts or '2026-01-01T00:00:00Z',
                                'room_id': row['room_id'],
                                'round_number': row['round_number'],
                                'game_id': row['game_id']
                            })
            except Exception as ex:
                print(f"[FindCount] Error parsing round_history row: {ex}")

        # 2. Query tournament_scores
        cursor = conn.execute("""
            SELECT ts.submitted_at, u.username, u.country_flag, ts.submitted_words, ts.tournament_id, ts.round_number
            FROM tournament_scores ts
            JOIN users u ON ts.user_id = u.id
            WHERE ts.submitted_words LIKE ?
        """, (f'%"{word}"%',))
        
        for row in cursor.fetchall():
            try:
                words = json.loads(row['submitted_words']) if row['submitted_words'] else []
                if isinstance(words, list):
                    for w_obj in words:
                        w_str = w_obj.get('word', '') if isinstance(w_obj, dict) else str(w_obj)
                        if w_str.upper() == word:
                            ts_val = (w_obj.get('timestamp') if isinstance(w_obj, dict) else None) or row['submitted_at']
                            if ts_val and isinstance(ts_val, (int, float)):
                                dt = datetime.datetime.fromtimestamp(ts_val, tz=datetime.timezone.utc)
                                iso_ts = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                            elif ts_val and isinstance(ts_val, str) and ('T' in ts_val or '-' in ts_val):
                                iso_ts = ts_val
                            else:
                                iso_ts = format_chicago_to_utc(row['submitted_at'])
                            
                            finds.append({
                                'username': row['username'],
                                'country_flag': row['country_flag'],
                                'timestamp': iso_ts or '2026-01-01T00:00:00Z',
                                'room_id': f"tournament_{row['tournament_id']}",
                                'round_number': row['round_number'],
                                'game_id': None
                            })
            except Exception as ex:
                print(f"[FindCount] Error parsing tournament_scores row: {ex}")

        # 3. Query private_match_turns
        cursor = conn.execute("""
            SELECT pmt.submitted_at, u.username, u.country_flag, pmt.submitted_words, pmt.match_id, pmt.round_number
            FROM private_match_turns pmt
            JOIN users u ON pmt.user_id = u.id
            WHERE pmt.submitted_words LIKE ?
              AND (pmt.match_id IS NULL OR (pmt.match_id NOT LIKE '%24h%' AND pmt.match_id NOT LIKE '%86400%' AND pmt.match_id NOT LIKE '%solo%'))
        """, (f'%"{word}"%',))
        
        for row in cursor.fetchall():
            try:
                words = json.loads(row['submitted_words']) if row['submitted_words'] else []
                if isinstance(words, list):
                    for w_obj in words:
                        w_str = w_obj.get('word', '') if isinstance(w_obj, dict) else str(w_obj)
                        if w_str.upper() == word:
                            ts_val = (w_obj.get('timestamp') if isinstance(w_obj, dict) else None) or row['submitted_at']
                            if ts_val and isinstance(ts_val, (int, float)):
                                dt = datetime.datetime.fromtimestamp(ts_val, tz=datetime.timezone.utc)
                                iso_ts = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                            elif ts_val and isinstance(ts_val, str) and ('T' in ts_val or '-' in ts_val):
                                iso_ts = ts_val
                            else:
                                iso_ts = format_chicago_to_utc(row['submitted_at'])
                            
                            finds.append({
                                'username': row['username'],
                                'country_flag': row['country_flag'],
                                'timestamp': iso_ts or '2026-01-01T00:00:00Z',
                                'room_id': f"private_{row['match_id']}",
                                'round_number': row['round_number'],
                                'game_id': None
                            })
            except Exception as ex:
                print(f"[FindCount] Error parsing private_match_turns row: {ex}")

    except Exception as e:
        print(f"[get_word_finds] DB Error: {e}")
    finally:
        conn.close()

    # 4. Check active/in-memory rooms for live finds not yet written to round_history
    # MANDATE: Never include Solo rooms, 24h rooms, or Multiplayer Subanagrams
    try:
        from game_room import room_manager
        if room_manager and hasattr(room_manager, 'rooms'):
            for r_id, room in list(room_manager.rooms.items()):
                # Exclude 24h rooms, Solo rooms, and Multiplayer Subanagrams
                if getattr(room, 'time_limit', 0) >= 7200 or getattr(room, 'is_solo', False):
                    continue
                g_type = str(getattr(room, 'game_type', '') or '').lower()
                if g_type in ('subanagrams', '24h', 'solo_accumulative') or g_type.startswith('solo'):
                    continue
                r_id_str = str(getattr(room, 'room_id', '') or '').lower()
                if '24h' in r_id_str or '86400' in r_id_str or 'solo' in r_id_str:
                    continue

                # If round history has already been saved for this round, don't re-add from in-memory
                if getattr(room, 'last_saved_round', None) == getattr(room, 'current_round', None) and getattr(room, 'state', '') == 'intermission':
                    continue
                players = list(room.players.values()) if isinstance(getattr(room, 'players', None), dict) else getattr(room, 'players', [])
                for p in players:
                    u_name = getattr(p, 'username', None)
                    if not u_name or u_name == 'System' or str(u_name).startswith('Guest_'):
                        continue
                    sw_list = getattr(p, 'submitted_words', []) or []
                    for sw in sw_list:
                        w_str = sw.get('word', '') if isinstance(sw, dict) else str(sw)
                        if w_str.upper() == word:
                            ts_val = (sw.get('timestamp') if isinstance(sw, dict) else None) or getattr(sw, 'get', lambda k: None)('time') or time.time()
                            if isinstance(ts_val, (int, float)):
                                dt = datetime.datetime.fromtimestamp(ts_val, tz=datetime.timezone.utc)
                                iso_ts = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                            elif isinstance(ts_val, str) and ('T' in ts_val or '-' in ts_val):
                                iso_ts = ts_val
                            else:
                                iso_ts = format_chicago_to_utc(str(ts_val))
                            
                            c_flag = getattr(p, 'country_flag', '')
                            if not any(f['username'] == u_name and f['timestamp'] == iso_ts for f in finds):
                                finds.append({
                                    'username': u_name,
                                    'country_flag': c_flag,
                                    'timestamp': iso_ts or '2026-01-01T00:00:00Z',
                                    'room_id': str(getattr(room, 'room_id', '')),
                                    'round_number': getattr(room, 'current_round', 1),
                                    'game_id': None
                                })
    except Exception as active_ex:
        print(f"[get_word_finds] Error querying active rooms: {active_ex}")

    # Deduplicate finds by username and close timestamp (within 120s from same user)
    finds.sort(key=lambda x: str(x.get('timestamp', '')))
    seen = set()
    user_last_ts = {}
    unique_finds = []
    for f in finds:
        uname = f.get('username')
        ts_str = str(f.get('timestamp', ''))
        is_dupe = False
        try:
            curr_dt = datetime.datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
            if uname in user_last_ts:
                prev_dt, prev_idx = user_last_ts[uname]
                if abs((curr_dt - prev_dt).total_seconds()) <= 120:
                    is_dupe = True
                    # If current item has game_id, upgrade previous item
                    if f.get('game_id'):
                        unique_finds[prev_idx]['game_id'] = f['game_id']
                        if f.get('room_id'):
                            unique_finds[prev_idx]['room_id'] = f['room_id']
                        if f.get('round_number'):
                            unique_finds[prev_idx]['round_number'] = f['round_number']
            if not is_dupe:
                user_last_ts[uname] = (curr_dt, len(unique_finds))
        except Exception:
            key = (uname, ts_str[:19])
            if key in seen:
                is_dupe = True
            seen.add(key)
        
        if not is_dupe:
            unique_finds.append(f)
    finds = unique_finds

    # Sort finds descending by timestamp string (newest first, oldest last)
    finds.sort(key=lambda x: str(x['timestamp']), reverse=True)
    if len(_WORD_FINDS_CACHE) > 1000:
        _WORD_FINDS_CACHE.clear()
    _WORD_FINDS_CACHE[word] = (now, finds)
    return finds

@app.route('/api/word_tally/<word>', methods=['GET'])
def get_word_tally_api(word):
    word = word.upper()
    finds = _get_word_finds(word)
    return jsonify({
        'word': word,
        'count': len(finds),
        'recent': finds[:10]
    })


@app.route('/api/donations/recent', methods=['GET'])
def get_recent_donations():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # 1. Top Lifetime Supporters (highest summed amount DESC)
        cursor_top = conn.execute("""
            SELECT donor_name, SUM(amount) as total_amount, MAX(is_anonymous) as is_anonymous, MAX(timestamp) as timestamp 
            FROM donations 
            WHERE status = 'confirmed' 
            GROUP BY donor_name 
            ORDER BY total_amount DESC 
            LIMIT 10
        """)
        rows_top = cursor_top.fetchall()
        top_list = []
        for r in rows_top:
            top_list.append({
                'donor_name': "Anonymous" if r['is_anonymous'] else r['donor_name'],
                'amount': r['total_amount'],
                'timestamp': r['timestamp']
            })

        # 2. Recent Supporters (newest timestamp DESC)
        cursor_recent = conn.execute("""
            SELECT donor_name, amount, is_anonymous, timestamp 
            FROM donations 
            WHERE status = 'confirmed' 
            ORDER BY timestamp DESC 
            LIMIT 10
        """)
        rows_recent = cursor_recent.fetchall()
        recent_list = []
        for r in rows_recent:
            recent_list.append({
                'donor_name': "Anonymous" if r['is_anonymous'] else r['donor_name'],
                'amount': r['amount'],
                'timestamp': r['timestamp']
            })

        # 3. Monthly Total (sum of confirmed donations in the current calendar month, UTC)
        cursor_month = conn.execute("""
            SELECT SUM(amount) as total 
            FROM donations 
            WHERE status = 'confirmed' 
              AND strftime('%Y-%m', timestamp) = strftime('%Y-%m', 'now')
        """)
        monthly_total = cursor_month.fetchone()['total'] or 0.0

        return jsonify({
            'top': top_list,
            'recent': recent_list,
            'monthly_total': monthly_total
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/')
def index():
    # USER REQUEST: once the user logs in, entering "morpheme.games" (or refreshing root)
    # should automatically take them to the lobby without having to login again.
    user_tz = 'auto'
    user_theme = 'default'
    user_settings = {}
    if 'user_id' in session:
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30)
            cursor = conn.execute('SELECT setting_key, setting_value FROM user_settings WHERE user_id = ?', (session['user_id'],))
            rows = cursor.fetchall()
            user_settings = {row[0]: row[1] for row in rows}
            if 'timezone' not in user_settings:
                u_row = conn.execute('SELECT timezone FROM users WHERE id = ?', (session['user_id'],)).fetchone()
                if u_row and u_row[0]:
                    user_settings['timezone'] = u_row[0]
            user_tz = user_settings.get('timezone', 'auto')
            user_theme = user_settings.get('app_theme', 'default')
            conn.close()
        except Exception as e:
            print(f"[index] Error loading initial settings: {e}")
    if 'lobby_guide_dismissed' in session and 'lobby_guide_dismissed' not in user_settings:
        user_settings['lobby_guide_dismissed'] = session['lobby_guide_dismissed']
    resp = make_response(render_template('index.html', initial_timezone=user_tz, initial_theme=user_theme, initial_theme_color=THEME_COLOR_MAP.get(user_theme, '#1a1a2e'), initial_settings=user_settings))
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp


THEME_COLOR_MAP = {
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
}


# Thread-safe CAPTCHA store to eliminate session-cookie race conditions
_CAPTCHA_STORE = {}
_CAPTCHA_LOCK = threading.Lock()

def _store_captcha(captcha_id, captcha_text):
    if not captcha_id:
        return
    now = time.time()
    with _CAPTCHA_LOCK:
        # Prune expired tokens (> 10 mins)
        expired = [k for k, v in _CAPTCHA_STORE.items() if (now - v[1]) > 600]
        for k in expired:
            _CAPTCHA_STORE.pop(k, None)
        _CAPTCHA_STORE[str(captcha_id)] = (captcha_text.upper(), now)

def _validate_captcha(captcha_id, submitted_captcha):
    if not submitted_captcha:
        return False
    submitted_upper = str(submitted_captcha).strip().upper()
    expected = None
    if captcha_id:
        with _CAPTCHA_LOCK:
            val = _CAPTCHA_STORE.pop(str(captcha_id), None)
            if val:
                text, created_at = val
                if (time.time() - created_at) <= 600:
                    expected = text
    if not expected:
        expected = session.pop('captcha_text', None)
    return bool(expected and submitted_upper == expected)

# Authentication endpoints
@app.route('/api/captcha', methods=['GET'])
def get_captcha():
    import random
    chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
    captcha_text = ''.join(random.choices(chars, k=5))
    
    captcha_id = request.args.get('id')
    if captcha_id:
        _store_captcha(captcha_id, captcha_text)
    session['captcha_text'] = captcha_text.upper()
    
    width = 150
    height = 50
    svg_parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background: #1a1a2e; border: 1px solid rgba(255,255,255,0.15); border-radius: 8px;">'
    ]
    
    # Noise lines
    for _ in range(6):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = random.randint(0, width)
        y2 = random.randint(0, height)
        color = random.choice(['#ff007f', '#00f0ff', '#ffaa00', '#00ff66', '#8800ff'])
        svg_parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.5" opacity="0.4"/>')
        
    # Noise dots
    for _ in range(40):
        cx = random.randint(0, width)
        cy = random.randint(0, height)
        r = random.uniform(1.0, 2.5)
        color = random.choice(['#ffffff', '#ff007f', '#00f0ff'])
        svg_parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}" opacity="0.3"/>')
        
    # Text
    font_families = ['sans-serif', 'monospace', 'serif']
    for i, char in enumerate(captcha_text):
        char_x = 15 + i * 26 + random.randint(-3, 3)
        char_y = 35 + random.randint(-5, 5)
        angle = random.randint(-25, 25)
        font_size = random.randint(22, 28)
        font_family = random.choice(font_families)
        font_weight = random.choice(['bold', '900'])
        color = random.choice(['#ffffff', '#00ffcc', '#ff007f', '#ffcc00', '#00f0ff'])
        
        svg_parts.append(
            f'<text x="{char_x}" y="{char_y}" '
            f'fill="{color}" font-size="{font_size}" font-family="{font_family}" font-weight="{font_weight}" '
            f'transform="rotate({angle} {char_x} {char_y})" '
            f'style="user-select: none;">{char}</text>'
        )
        
    svg_parts.append('</svg>')
    svg_data = ''.join(svg_parts)
    
    from flask import Response
    return Response(svg_data, mimetype='image/svg+xml')


def send_verification_email(user_email, username, code):
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    subject = f"Your MORPHEME Verification Code: {code}"
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
                background-color: #0b0c10;
                color: #c5c6c7;
                padding: 40px 20px;
                margin: 0;
            }}
            .card {{
                max-width: 500px;
                margin: 0 auto;
                background: #1f2833;
                border: 2px solid #ff007f;
                border-radius: 16px;
                padding: 30px;
                box-shadow: 0 8px 32px rgba(255, 0, 127, 0.15);
                text-align: center;
            }}
            .logo {{
                font-size: 24px;
                font-weight: 800;
                letter-spacing: 2px;
                color: #ffffff;
                margin-bottom: 20px;
            }}
            .logo span {{
                color: #ff007f;
            }}
            .title {{
                font-size: 20px;
                font-weight: 600;
                color: #ffffff;
                margin-bottom: 15px;
            }}
            .instructions {{
                font-size: 14px;
                line-height: 1.6;
                margin-bottom: 25px;
                color: #8f94a5;
            }}
            .code-box {{
                display: inline-block;
                background: rgba(0, 0, 0, 0.4);
                border: 1px dashed #ff007f;
                border-radius: 12px;
                padding: 15px 40px;
                font-size: 32px;
                font-weight: 800;
                letter-spacing: 6px;
                color: #ffffff;
                text-shadow: 0 0 10px rgba(255, 0, 127, 0.5);
                margin: 15px 0;
            }}
            .footer {{
                font-size: 11px;
                color: #555866;
                margin-top: 30px;
                line-height: 1.4;
            }}
        </style>
    </head>
    <body>
        <div class="card">
            <div class="logo">M<span>ORPHEME</span></div>
            <div class="title">Verify Your Account</div>
            <p class="instructions">Hello <strong>{username}</strong>,<br>Welcome to Morpheme! Use the 6-digit verification code below to activate your account and start climbing the leaderboard:</p>
            <div class="code-box">{code}</div>
            <p class="instructions" style="margin-top: 25px; font-size: 12px;">This code is valid for 15 minutes. If you did not sign up for Morpheme, please ignore this email.</p>
            <div class="footer">
                &copy; 2026 Morpheme Games. All rights reserved.<br>
                This is an automated system email. Please do not reply.
            </div>
        </div>
    </body>
    </html>
    """

    # Print to logs first as fallback / reference
    print("\n" + "="*80)
    print(f" [EMAIL VERIFICATION] To: {user_email} | Username: {username}")
    print(f" [CODE]: {code}")
    print("="*80 + "\n")

    import json
    import time

    data = {
        "from": "Morpheme <noreply@morpheme.games>",
        "to": [user_email],
        "subject": subject,
        "html": html_content
    }
    
    resend_api_key = os.environ.get("RESEND_API_KEY", "").strip()
    if not resend_api_key:
        _env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
        if os.path.exists(_env_file):
            load_dotenv(dotenv_path=_env_file, override=True)
            resend_api_key = os.environ.get("RESEND_API_KEY", "").strip()

    if not resend_api_key:
        print("[Email] ERROR: RESEND_API_KEY environment variable not set. Cannot send email.")
        with open("email_error.log", "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] FAILED: RESEND_API_KEY not set\n")
        return

    try:
        print(f"[Email] Sending verification email to {user_email} via Resend API...")
        res = requests.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {resend_api_key}",
                "Content-Type": "application/json"
            },
            json=data,
            timeout=10
        )
        resp_json = res.json() if res.text else {}
        if res.status_code >= 400 or resp_json.get("statusCode") or resp_json.get("name") == "validation_error":
            raise RuntimeError(f"Resend API error (HTTP {res.status_code}): {res.text}")
        print(f"[Email] Successfully sent email via Resend: {res.text}")
        with open("email_error.log", "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Success sending to {user_email}: {res.text}\n")
    except Exception as e:
        print(f"[Email] Failed to deliver verification email: {e}")
        with open("email_error.log", "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] FAILED to send to {user_email}: {e}\n")
        print("[Email] Warning: Could not deliver verification email over Resend. Code printed to logs.")


@app.route('/api/send-signup-verification', methods=['POST'])
def send_signup_verification():
    data = request.get_json()
    username = data.get('username', '').strip()
    email = data.get('email', '').strip()
    flag = data.get('flag', '').strip()
    
    print(f"[Route] /api/send-signup-verification hit for '{username}' <{email}>")
    
    if not username or not email:
        return jsonify({'error': 'Username and email are required'}), 400

    if not flag or flag.lower() in ('none', 'null', 'undefined') or len(flag) > 32:
        return jsonify({'error': 'Flag selection is required'}), 400
        
    import re
    if not re.match(r'^[a-zA-Z0-9_]{4,16}$', username):
        return jsonify({'error': 'Username must be 4 to 16 characters (letters, numbers, underscores only)'}), 400
        
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (username,))
        if cursor.fetchone():
            return jsonify({'error': 'Username already exists'}), 400
            
        cursor = conn.execute('SELECT id FROM users WHERE email = ?', (email,))
        if cursor.fetchone():
            return jsonify({'error': 'Email is already registered'}), 400
    except Exception as e:
        print(f"[SendVerificationCheckError] {e}")
        return jsonify({'error': 'Database error. Please try again.'}), 500
    finally:
        if 'conn' in locals():
            conn.close()
            
    # Generate 6-digit verification code
    import random
    code = str(random.randint(100000, 999999))
    session['signup_code'] = code
    session['signup_email'] = email
    session['signup_username'] = username
    session['signup_code_expires'] = time.time() + 900 # 15 minutes
    
    # Send verification email in a background thread
    import threading
    threading.Thread(target=send_verification_email, args=(email, username, code), daemon=True).start()
    
    return jsonify({'success': True, 'message': 'Verification code sent to your email. Please check your Junk mail in 1 or 2 minutes if you do not see it.'})


@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')
    flag = data.get('flag', '').strip()
    code = data.get('code', '').strip()
    captcha_val = data.get('captcha', '')
    captcha_id = data.get('captcha_id')
    
    if not _validate_captcha(captcha_id, captcha_val):
        return jsonify({'error': 'Incorrect or expired CAPTCHA. Please click on the CAPTCHA image to refresh and try again.'}), 400
        
    # Check if client IP is currently under timeout
    client_ip = get_client_ip(request)
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(None, client_ip=client_ip)
    if is_to:
        return jsonify({'error': f'Your IP address is currently restricted from creating accounts for another {rem_str}.\nReason: {reason_val}'}), 403

    # Username validation
    import re
    if not isinstance(username, str) or not re.match(r'^[a-zA-Z0-9_]{4,16}$', username):
        return jsonify({'error': 'Username must be 4 to 16 characters (letters, numbers, underscores only)'}), 400

    if username.lower().startswith('guest_'):
        return jsonify({'error': 'Usernames starting with "Guest_" are reserved for guest accounts. Please choose another username.'}), 400

    # AI Username Moderation (prohibiting slurs, X-rated, and abusive handles)
    mod_res = moderate_content(text=username, is_username=True)
    if mod_res.get("inappropriate"):
        return jsonify({'error': f"Inappropriate username: {mod_res.get('reason')}. Please choose a clean, friendly username."}), 400

    if not email:
        return jsonify({'error': 'Email is required'}), 400

    if len(password) < 6:
        return jsonify({'error': 'Password must be 6+ characters'}), 400
        
    if not flag or flag.lower() in ('none', 'null', 'undefined') or len(flag) > 32:
        return jsonify({'error': 'Flag selection is required'}), 400
        
    # Verify the code from session
    saved_code = session.get('signup_code')
    saved_email = session.get('signup_email')
    saved_expires = session.get('signup_code_expires', 0)
    
    if not saved_code or saved_code != code:
        return jsonify({'error': 'Incorrect email verification code. Please request a new email or check the code.'}), 400
        
    if not saved_email or saved_email.lower() != email.lower():
        return jsonify({'error': 'The entered email does not match the verification code destination.'}), 400
        
    if time.time() > saved_expires:
        return jsonify({'error': 'Verification code has expired. Please send the email again.'}), 400
    
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        
        # Check if username already exists case-insensitively
        cursor = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (username,))
        if cursor.fetchone():
            return jsonify({'error': 'Username already exists'}), 400
            
        # Check if email already exists
        cursor = conn.execute('SELECT id FROM users WHERE email = ?', (email,))
        if cursor.fetchone():
            return jsonify({'error': 'Email is already registered'}), 400
            
        password_hash = generate_password_hash(password, method='pbkdf2:sha256')
        client_ip = get_client_ip()
        
        # Insert user cleanly
        cursor = conn.execute('INSERT INTO users (username, password_hash, email, is_verified, country_flag, registration_ip, last_ip) VALUES (?, ?, ?, 1, ?, ?, ?)',
                    (username, password_hash, email, flag, client_ip, client_ip))
        user_id = cursor.lastrowid
        
        # Insert default settings for the new user
        default_settings = [
            ('board_sizes', '{"4x4":82,"4x6":82,"5x7":65,"6x8":54}'),
            ('corner_cutoff', '31')
        ]
        for key, val in default_settings:
            conn.execute('INSERT INTO user_settings (user_id, setting_key, setting_value) VALUES (?, ?, ?)', (user_id, key, val))
            
        conn.commit()
        
        cursor = conn.execute('SELECT id, rating FROM users WHERE username = ? COLLATE NOCASE', (username,))
        user = cursor.fetchone()
        
        # Clear the verification session data
        session.pop('signup_code', None)
        session.pop('signup_email', None)
        session.pop('signup_username', None)
        session.pop('signup_code_expires', None)
        
        # Automatically log the user in!
        auth_token = uuid.uuid4().hex
        conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
        conn.execute('INSERT INTO user_auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)', (auth_token, user[0], time.time()))
        conn.execute('UPDATE users SET auth_token = ? WHERE id = ?', (auth_token, user[0]))
        conn.commit()

        session['user_id'] = user[0]
        session['username'] = username
        session['email'] = email
        session.pop('is_guest', None)
        session['_morpheme_login_time'] = time.time()
        session.permanent = True
        track_daily_login(user[0], username=username, is_guest=0)
        
        return jsonify({'success': True, 'username': username, 'email': email, 'rating': user[1], 'auth_token': auth_token})
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Username already exists'}), 400
    except Exception as e:
        print(f"[RegisterError] {e}")
        return jsonify({'error': 'Database error during registration. Please try again.'}), 500
    finally:
        if 'conn' in locals():
            conn.close()


@app.route('/api/admin/delete-user-by-email', methods=['GET'])
def delete_user_by_email():
    email = request.args.get('email')
    if not email:
        return "Email parameter is required", 400
        
    try:
        import sqlite3
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.execute('DELETE FROM users WHERE email = ?', (email,))
        conn.commit()
        count = cursor.rowcount
        conn.close()
        return f"Successfully deleted {count} accounts with email {email}"
    except Exception as e:
        return f"Error: {e}", 500


@app.route('/api/admin/logs', methods=['GET'])
def view_logs():
    import os
    try:
        lines = 100
        output = []
        
        if os.path.exists('server.log'):
            with open('server.log', 'r') as f:
                output.append("=== server.log ===\n")
                output.extend(f.readlines()[-lines:])
                
        if os.path.exists('server_debug_test.log'):
            with open('server_debug_test.log', 'r') as f:
                output.append("\n=== server_debug_test.log ===\n")
                output.extend(f.readlines()[-lines:])
                
        if os.path.exists('boggle_server_console.log'):
            with open('boggle_server_console.log', 'r') as f:
                output.append("\n=== boggle_server_console.log ===\n")
                output.extend(f.readlines()[-lines:])
                
        if os.path.exists('email_error.log'):
            with open('email_error.log', 'r') as f:
                output.append("\n=== email_error.log ===\n")
                output.extend(f.readlines()[-lines:])
                
        if os.path.exists('login_debug.log'):
            with open('login_debug.log', 'r') as f:
                output.append("\n=== login_debug.log ===\n")
                output.extend(f.readlines()[-lines:])
                
        return "<pre>" + "".join(output) + "</pre>"
    except Exception as e:
        return f"Error: {e}", 500


@app.route('/api/login', methods=['POST'])
def login():
    try:
        # Debug log to see if mobile request reaches the server
        try:
            with open('login_debug.log', 'a') as f:
                f.write(f"[{time.time()}] Login call. Data: {request.data.decode('utf-8', errors='ignore')}\n")
        except Exception as e_log:
            print(f"Debug log error: {e_log}")
            
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Invalid request data'}), 200
            
        username = (data.get('username') or '').strip()
        password = data.get('password')
        captcha_val = data.get('captcha', '')
        captcha_id = data.get('captcha_id')
        
        if not _validate_captcha(captcha_id, captcha_val):
            return jsonify({'success': False, 'error': 'Incorrect or expired CAPTCHA. Please click on the CAPTCHA image to refresh and try again.'}), 200

        client_ip = get_client_ip()
        u_lower = username.lower()
        
        # Check in-memory ban cache or database
        if (client_ip and client_ip in BANNED_IPS_CACHE) or (u_lower and u_lower in BANNED_USERNAMES_REASONS):
            ban_reason = BANNED_USERNAMES_REASONS.get(u_lower) or BANNED_IPS_REASONS.get(client_ip) or "Violation of community rules"
            return jsonify({
                'success': False,
                'banned': True,
                'is_banned': True,
                'ban_reason': ban_reason,
                'error': f'This account has been permanently banned from Morpheme.\nReason: {ban_reason}'
            }), 200

        conn = sqlite3.connect(DB_PATH, timeout=30)
        
        # Also check ip_bans directly in case it was just added
        ban_row = conn.execute("SELECT reason FROM ip_bans WHERE (banned_username = ? COLLATE NOCASE AND banned_username != '') OR (ip_address = ? AND ip_address != '') ORDER BY id DESC LIMIT 1", (username, client_ip)).fetchone()
        if ban_row:
            ban_reason = ban_row[0] or "Violation of community rules"
            conn.close()
            return jsonify({
                'success': False,
                'banned': True,
                'is_banned': True,
                'ban_reason': ban_reason,
                'error': f'This account has been permanently banned from Morpheme.\nReason: {ban_reason}'
            }), 200

        cursor = conn.execute('SELECT id, password_hash, email, username, country_flag FROM users WHERE username = ? COLLATE NOCASE', (username,))
        user = cursor.fetchone()
        
        if not user or not check_password_hash(user[1], password):
            conn.close()
            return jsonify({'success': False, 'error': 'Invalid username or password'}), 200
        
        canonical_username = user[3]
        country_flag = user[4] or '🏳️'
        auth_token = uuid.uuid4().hex
        client_ip = get_client_ip()
        conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
        conn.execute('INSERT INTO user_auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)', (auth_token, user[0], time.time()))
        conn.execute('UPDATE users SET auth_token = ?, last_ip = ? WHERE id = ?', (auth_token, client_ip, user[0]))
        conn.commit()
        conn.close()

        session['user_id'] = user[0]
        session['username'] = canonical_username
        session['email'] = user[2]
        session.pop('is_guest', None) # Clear guest flag if present
        session['_morpheme_login_time'] = time.time()
        session.permanent = True
        track_daily_login(user[0], username=canonical_username, is_guest=0)
        
        return jsonify({
            'success': True, 
            'user_id': user[0],
            'username': canonical_username, 
            'email': user[2],
            'country_flag': country_flag,
            'is_mod': is_mod(canonical_username),
            'auth_token': auth_token
        })
    except Exception as e:
        print(f"[LoginError] {e}")
        return jsonify({'success': False, 'error': f'Server error: {e}'}), 200


@app.route('/api/auth/auto-login', methods=['POST'])
def auto_login():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Invalid request'}), 200
        token = data.get('auth_token')
        if not token:
            return jsonify({'success': False, 'error': 'Token missing'}), 200
            
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
        cursor = conn.execute(
            'SELECT u.id, u.username, u.email, u.rating, u.country_flag FROM user_auth_tokens t JOIN users u ON u.id = t.user_id WHERE t.token = ?',
            (token,)
        )
        user = cursor.fetchone()
        if not user:
            cursor = conn.execute('SELECT id, username, email, rating, country_flag FROM users WHERE auth_token = ?', (token,))
            user = cursor.fetchone()
        
        if user:
            client_ip = get_client_ip()
            conn.execute('UPDATE users SET last_ip = ? WHERE id = ?', (client_ip, user[0]))
            conn.commit()
        conn.close()
        
        if not user:
            return jsonify({'success': False, 'error': 'Invalid or expired token'}), 200
            
        is_guest_user = str(user[1]).startswith('Guest_')
        session['user_id'] = user[0]
        session['username'] = user[1]
        session['email'] = user[2]
        if is_guest_user:
            session['is_guest'] = True
        else:
            session.pop('is_guest', None)
        session['_morpheme_login_time'] = time.time()
        session.permanent = True
        track_daily_login(user[0], username=user[1], is_guest=1 if is_guest_user else 0)
        
        return jsonify({
            'success': True,
            'user_id': user[0],
            'username': user[1],
            'email': user[2],
            'rating': user[3],
            'country_flag': user[4] or '🏳️',
            'is_guest': is_guest_user,
            'is_mod': False if is_guest_user else is_mod(user[1])
        })
    except Exception as e:
        print(f"[AutoLoginError] {e}")
        return jsonify({'success': False, 'error': str(e)}), 200


def compute_store_monthly_dates():
    """Computes the current and next scheduled monthly Store update dates anchored on the 16th of each month."""
    now = datetime.datetime.now()
    if now.day >= 16:
        last_dt = datetime.date(now.year, now.month, 16)
        if now.month == 12:
            next_dt = datetime.date(now.year + 1, 1, 16)
        else:
            next_dt = datetime.date(now.year, now.month + 1, 16)
    else:
        if now.month == 1:
            last_dt = datetime.date(now.year - 1, 12, 16)
        else:
            last_dt = datetime.date(now.year, now.month - 1, 16)
        next_dt = datetime.date(now.year, now.month, 16)

    month_names = ["", "January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    last_str = f"{month_names[last_dt.month]} {last_dt.day}, {last_dt.year}"
    next_str = f"{month_names[next_dt.month]} {next_dt.day}, {next_dt.year}"
    return last_str, next_str


@app.route('/api/store/catalog', methods=['GET'])
def get_store_catalog():
    try:
        catalog_path = os.path.join(app.static_folder, 'data', 'store_catalog.json')
        if os.path.exists(catalog_path):
            with open(catalog_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Ensure monthly update dates dynamically roll forward on the 16th of each month
            current_last, next_sched = compute_store_monthly_dates()
            needs_disk_sync = False

            if data.get('last_catalog_update') != current_last or data.get('next_scheduled_update') != next_sched:
                data['last_catalog_update'] = current_last
                data['next_scheduled_update'] = next_sched
                needs_disk_sync = True

            if needs_disk_sync:
                for prod in data.get('products', []):
                    prod['last_changed_date'] = current_last
                try:
                    with open(catalog_path, 'w', encoding='utf-8') as f_out:
                        json.dump(data, f_out, indent=4)
                except Exception as write_err:
                    print(f"[StoreCatalogUpdateError] {write_err}")

            resp = jsonify(data)
            resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
            return resp
        return jsonify({'error': 'Catalog not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def purge_guest_user(user_id, username):
    """Permanently delete a guest user and all related records across all database tables."""
    if not user_id or not username:
        return
    # Strict safeguard: ensure only accounts starting with 'Guest_' can ever be purged by this function
    if not str(username).startswith('Guest_'):
        return
        
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        with conn:
            # Foreign-keyed / user_id tables
            conn.execute("DELETE FROM user_settings WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM user_ratings WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM round_history WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM daily_score_sums WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM match_invites WHERE sender_id = ?", (user_id,))
            conn.execute("DELETE FROM private_match_players WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM private_match_starts WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM private_match_turns WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM private_matches WHERE creator_id = ?", (user_id,))
            conn.execute("DELETE FROM private_messages WHERE sender_id = ? OR receiver_id = ?", (user_id, user_id))
            conn.execute("DELETE FROM friends WHERE user_id = ? OR friend_id = ?", (user_id, user_id))
            tournament_manager.handle_user_banned(user_id, conn=conn)
            conn.execute("DELETE FROM forum_comments WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM forum_posts WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM forum_reactions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM forum_thread_bookmarks WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM donations WHERE user_id = ?", (user_id,))
            
            # Name-based string deletions
            conn.execute("DELETE FROM match_invites WHERE recipient_username = ? COLLATE NOCASE", (username,))
            conn.execute("DELETE FROM private_match_players WHERE username = ? COLLATE NOCASE", (username,))
            conn.execute("DELETE FROM private_messages WHERE sender_username = ? COLLATE NOCASE", (username,))
            
            # Finally, delete from users table
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            
        conn.close()
        
        # Remove from active lobby/room managers
        try:
            from game_room import room_manager, lobby_manager
            lobby_manager.remove_user(user_id)
            room_manager.remove_presence(user_id)
        except Exception:
            pass
            
        print(f"[GuestCleanup] Successfully purged all data for guest {username} (ID: {user_id}) on logout.")
    except Exception as e:
        print(f"[GuestCleanup] Error purging guest {username} (ID: {user_id}): {e}")


@app.route('/api/logout', methods=['POST'])
def logout():
    try:
        user_id = session.get('user_id')
        username = session.get('username')
        is_guest = session.get('is_guest', False) or (username and str(username).startswith('Guest_'))
        
        req_data = request.get_json(silent=True) or {}
        req_token = req_data.get('auth_token')
        if user_id:
            if is_guest:
                with get_db() as conn:
                    conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
                    conn.execute('DELETE FROM user_auth_tokens WHERE user_id = ?', (user_id,))
                purge_guest_user(user_id, username)
            else:
                with get_db() as conn:
                    conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
                    if req_token:
                        conn.execute('DELETE FROM user_auth_tokens WHERE token = ? AND user_id = ?', (req_token, user_id))
                        conn.execute('UPDATE users SET auth_token = NULL WHERE id = ? AND auth_token = ?', (user_id, req_token))
                    else:
                        conn.execute('UPDATE users SET auth_token = NULL WHERE id = ?', (user_id,))
    except Exception as e:
        print(f"[LogoutError] Error during logout: {e}")
    finally:
        session.clear()
        
    resp = jsonify({'success': True})
    cookie_name = app.config.get('SESSION_COOKIE_NAME', 'session')
    resp.delete_cookie(cookie_name, path='/')
    return resp

@app.route('/api/user/account-info', methods=['GET'])
def get_account_info():
    try:
        user_id = session.get('user_id')
        if not user_id or session.get('is_guest', False):
            return jsonify({'success': False, 'is_guest': True, 'error': 'Not logged in as a registered user'}), 200
        
        with get_db(row_factory=sqlite3.Row, auto_commit=False) as conn:
            row = conn.execute('SELECT username, email FROM users WHERE id = ?', (user_id,)).fetchone()
        
        if not row:
            return jsonify({'success': False, 'error': 'User not found'}), 404
            
        return jsonify({
            'success': True,
            'username': row['username'],
            'email': row['email'] or ''
        })
    except Exception as e:
        print(f"[get_account_info] Error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/user/change-password', methods=['POST'])
def change_password():
    try:
        user_id = session.get('user_id')
        if not user_id or session.get('is_guest', False):
            return jsonify({'success': False, 'error': 'Please log in to a registered account to change your password.'}), 403
        
        data = request.get_json() or {}
        current_password = data.get('current_password', '').strip()
        new_password = data.get('new_password', '').strip()
        confirm_password = data.get('confirm_password', '').strip()
        
        if not current_password:
            return jsonify({'success': False, 'error': 'Please enter your current password.'}), 400
        if not new_password:
            return jsonify({'success': False, 'error': 'Please enter a new password.'}), 400
        if len(new_password) < 4:
            return jsonify({'success': False, 'error': 'New password must be at least 4 characters long.'}), 400
        if new_password != confirm_password:
            return jsonify({'success': False, 'error': 'New password and confirmation do not match.'}), 400
            
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.execute('SELECT password_hash FROM users WHERE id = ?', (user_id,))
        row = cursor.fetchone()
        
        if not row or not check_password_hash(row[0], current_password):
            conn.close()
            return jsonify({'success': False, 'error': 'Current password is incorrect.'}), 400
            
        new_hash = generate_password_hash(new_password, method='pbkdf2:sha256')
        conn.execute('UPDATE users SET password_hash = ? WHERE id = ?', (new_hash, user_id))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': 'Password changed successfully!'})
    except Exception as e:
        print(f"[change_password] Error: {e}")
        return jsonify({'success': False, 'error': f'Failed to change password: {str(e)}'}), 500

@app.route('/api/user/change-email', methods=['POST'])
def change_email():
    try:
        user_id = session.get('user_id')
        if not user_id or session.get('is_guest', False):
            return jsonify({'success': False, 'error': 'Please log in to a registered account to change your email.'}), 403
        
        data = request.get_json() or {}
        new_email = data.get('new_email', '').strip()
        
        if not new_email:
            return jsonify({'success': False, 'error': 'Please enter a new email address.'}), 400
            
        import re
        email_regex = r'^[^@\s]+@[^@\s]+\.[^@\s]+$'
        if not re.match(email_regex, new_email):
            return jsonify({'success': False, 'error': 'Please enter a valid email address.'}), 400
            
        conn = sqlite3.connect(DB_PATH, timeout=30)
        cursor = conn.execute('SELECT id FROM users WHERE email = ? COLLATE NOCASE AND id != ?', (new_email, user_id))
        existing = cursor.fetchone()
        if existing:
            conn.close()
            return jsonify({'success': False, 'error': 'This email address is already registered to another account.'}), 400
            
        conn.execute('UPDATE users SET email = ? WHERE id = ?', (new_email, user_id))
        conn.commit()
        conn.close()
        
        session['email'] = new_email
        return jsonify({'success': True, 'message': 'Email address changed successfully!', 'email': new_email})
    except Exception as e:
        print(f"[change_email] Error: {e}")
        return jsonify({'success': False, 'error': f'Failed to change email: {str(e)}'}), 500


@app.route('/api/presence/leave', methods=['POST'])
def presence_leave():
    """Beacon endpoint for browser close"""
    if 'user_id' in session:
        room_manager.remove_presence(session['user_id'])
    return '', 204

@app.route('/api/guest-login', methods=['POST'])
def guest_login():
    data = request.get_json() or {}
    captcha_val = data.get('captcha', '')
    captcha_id = data.get('captcha_id')
    
    if not _validate_captcha(captcha_id, captcha_val):
        return jsonify({'error': 'Incorrect or expired CAPTCHA. Please click on the CAPTCHA image to refresh and try again.'}), 400

    import random
    import string
    
    digit_ranges = [
        (10000, 99999),             # 5 digits
        (100000, 999999),           # 6 digits
        (1000000, 9999999),         # 7 digits
        (10000000, 99999999),       # 8 digits
        (100000000, 999999999),     # 9 digits
        (1000000000, 9999999999),   # 10 digits
    ]
    max_attempts = 24
    for attempt in range(max_attempts):
        low, high = digit_ranges[min(attempt // 4, len(digit_ranges) - 1)]
        guest_id = random.randint(low, high)
        guest_username = f'Guest_{guest_id}'
        
        # Create DB entry for guest so PMs work (they need a real ID in the users table)
        # Give them a random password hash that they'll never know/need
        dummy_password = ''.join(random.choices(string.ascii_letters + string.digits, k=16))
        password_hash = generate_password_hash(dummy_password, method='pbkdf2:sha256')
        
        conn = sqlite3.connect(DB_PATH, timeout=30)
        try:
            cursor = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                                 (guest_username, password_hash))
            new_user_id = cursor.lastrowid

            # Insert default settings for the guest user
            default_settings = [
                ('board_sizes', '{"4x4":82,"4x6":82,"5x7":65,"6x8":54}'),
                ('corner_cutoff', '31')
            ]
            for key, val in default_settings:
                conn.execute('INSERT INTO user_settings (user_id, setting_key, setting_value) VALUES (?, ?, ?)', (new_user_id, key, val))

            auth_token = uuid.uuid4().hex
            conn.execute('CREATE TABLE IF NOT EXISTS user_auth_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at REAL NOT NULL)')
            conn.execute('INSERT INTO user_auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)', (auth_token, new_user_id, time.time()))
            conn.execute('UPDATE users SET auth_token = ? WHERE id = ?', (auth_token, new_user_id))
            conn.commit()
            
            session['user_id'] = new_user_id
            session['username'] = guest_username
            session['is_guest'] = True
            session['_morpheme_login_time'] = time.time()
            session.permanent = True
            track_daily_login(new_user_id, username=guest_username, is_guest=1)
            
            return jsonify({'success': True, 'username': guest_username, 'auth_token': auth_token})
        except Exception as e:
            if 'UNIQUE' in str(e) and attempt < max_attempts - 1:
                continue
            return jsonify({'error': f'Guest login failed: {str(e)}'}), 500
        finally:
            conn.close()

@app.route('/api/session', methods=['GET'])
def get_session():
    if 'user_id' in session:
        room_manager.update_presence(session['user_id'])
        touch_user_last_visited(session['user_id'])
        track_daily_login(session['user_id'], username=session.get('username'), is_guest=session.get('is_guest'))
        
        # Fetch fresh rating from DB
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.execute('SELECT rating FROM users WHERE id = ?', (session['user_id'],))
            rating_row = cursor.fetchone()
            rating = rating_row[0] if rating_row else 0
            conn.close()
        except Exception as e:
            print(f"[Session] Failed to fetch rating: {e}")
            rating = 0

        return jsonify({
            'authenticated': True,
            'user_id': session['user_id'],
            'username': session['username'],
            'email': session.get('email', ''),
            'is_guest': session.get('is_guest', False),
            'rating': rating,
            'is_mod': is_mod(session['username'])
        })
    return jsonify({'authenticated': False})

@app.route('/api/profile/update_flag', methods=['POST'])
def update_flag():
    if 'user_id' not in session:
        return jsonify({'error': 'Not logged in'}), 401
    
    if session.get('is_guest'):
        return jsonify({'error': 'Guest accounts cannot update profile'}), 403
        
    data = request.get_json()
    flag = data.get('flag')
    
    if not flag:
        return jsonify({'error': 'No flag provided'}), 400
        
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.execute('UPDATE users SET country_flag = ? WHERE id = ?', (flag, session['user_id']))
        conn.commit()
        conn.close()
        invalidate_profile_cache(session.get('username'))
        return jsonify({'success': True})
    except Exception as e:
        print(f"Flag update error: {e}")
        return jsonify({'error': 'Update failed'}), 500

@app.route('/api/profile/update', methods=['POST'])
def update_profile():
    if 'user_id' not in session:
        return jsonify({'error': 'Not logged in'}), 401
    
    if session.get('is_guest'):
        return jsonify({'error': 'Guest accounts cannot update profile'}), 403
        
    client_ip = get_client_ip(request)
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(session['user_id'], client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Temporary restriction'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.\nReason: {r_text}', 'timed_out': True, 'remaining': rem_str}), 403

    data = request.get_json()
    fields = ['full_name', 'age', 'gender', 'location', 'quote', 'description', 'proof_url', 'timezone']
    updates = {k: v for k, v in data.items() if k in fields}
    
    if not updates:
        return jsonify({'error': 'No valid fields provided'}), 400
        
    # Enforce strict character limits
    if 'quote' in updates:
        updates['quote'] = str(updates['quote'])[:150]
    if 'description' in updates:
        updates['description'] = str(updates['description'])[:10000]
    if 'full_name' in updates:
        updates['full_name'] = str(updates['full_name'])[:50]
    if 'age' in updates:
        updates['age'] = str(updates['age'])[:3]
    if 'gender' in updates:
        updates['gender'] = str(updates['gender'])[:25]
    for k in ['location', 'proof_url', 'timezone']:
        if k in updates:
            updates[k] = str(updates[k])[:100]

    # Collect all user-supplied profile text for spam and AI content moderation
    profile_text_parts = []
    for f in ['full_name', 'quote', 'description', 'location']:
        val = str(updates.get(f) or '').strip()
        if val:
            profile_text_parts.append(f"{f}: {val}")

    if profile_text_parts:
        text_to_check = "\n".join(profile_text_parts)
        is_blocked, spam_msg, is_penalty = check_flood_and_spam(session['user_id'], client_ip, text_to_check, context='profile')
        if is_blocked:
            if is_penalty:
                apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=spam_msg)
            return jsonify({'error': spam_msg}), 400

        mod_res = moderate_content(text=text_to_check)
        if mod_res.get("inappropriate"):
            reason = f"Profile text violation: {mod_res.get('reason')}"
            penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({'error': f"Inappropriate profile content: {mod_res.get('reason')}.{dur_msg}"}), 400
        
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
        values = list(updates.values())
        values.append(session['user_id'])
        
        conn.execute(f'UPDATE users SET {set_clause} WHERE id = ?', values)
        if 'timezone' in updates:
            conn.execute('''
                INSERT INTO user_settings (user_id, setting_key, setting_value)
                VALUES (?, 'timezone', ?)
                ON CONFLICT(user_id, setting_key)
                DO UPDATE SET setting_value=excluded.setting_value
            ''', (session['user_id'], str(updates['timezone'])))
        conn.commit()
        conn.close()
        invalidate_profile_cache(session.get('username'))
        return jsonify({'success': True})
    except Exception as e:
        print(f"Profile update error: {e}")
        return jsonify({'error': 'Update failed'}), 500
        
# Daily User & Guest Logins Tracker
_DAILY_LOGINS_LOCK = threading.Lock()
_DAILY_LOGINS_CACHE = {
    'date': None,
    'registered_uids': set(),
    'guest_uids': set()
}

def init_daily_logins_db(conn):
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_user_logins (
                date_str TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                is_guest INTEGER NOT NULL DEFAULT 0,
                username TEXT,
                last_seen REAL,
                PRIMARY KEY (date_str, user_id)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_daily_logins_date ON daily_user_logins(date_str)")
        conn.commit()
    except Exception as e:
        print(f"[init_daily_logins_db] Error: {e}")

def track_daily_login(user_id, username=None, is_guest=None):
    if not user_id:
        return
    try:
        uid = int(user_id)
        if uid <= 0:
            return
    except (ValueError, TypeError):
        return

    chicago_now = datetime.datetime.now(DAILY_TZ)
    today_str = chicago_now.strftime('%Y-%m-%d')
    now_ts = time.time()

    with _DAILY_LOGINS_LOCK:
        if _DAILY_LOGINS_CACHE['date'] != today_str:
            _DAILY_LOGINS_CACHE['date'] = today_str
            _DAILY_LOGINS_CACHE['registered_uids'] = set()
            _DAILY_LOGINS_CACHE['guest_uids'] = set()
            try:
                conn = sqlite3.connect(DB_PATH, timeout=10)
                init_daily_logins_db(conn)
                cur = conn.execute("SELECT user_id, is_guest FROM daily_user_logins WHERE date_str = ?", (today_str,))
                for r_uid, r_is_guest in cur.fetchall():
                    if r_is_guest:
                        _DAILY_LOGINS_CACHE['guest_uids'].add(r_uid)
                    else:
                        _DAILY_LOGINS_CACHE['registered_uids'].add(r_uid)
                conn.close()
            except Exception as e:
                print(f"[track_daily_login] Cache load error: {e}")

        if uid in _DAILY_LOGINS_CACHE['registered_uids'] or uid in _DAILY_LOGINS_CACHE['guest_uids']:
            return

        if is_guest is None:
            if username and str(username).startswith('Guest_'):
                is_guest = 1
            else:
                try:
                    conn = sqlite3.connect(DB_PATH, timeout=5)
                    cur = conn.execute("SELECT username FROM users WHERE id = ?", (uid,))
                    row = cur.fetchone()
                    conn.close()
                    if row and row[0] and str(row[0]).startswith('Guest_'):
                        is_guest = 1
                    else:
                        is_guest = 0
                    if row and not username:
                        username = row[0]
                except Exception:
                    is_guest = 0
        else:
            is_guest = 1 if is_guest else 0

        if is_guest:
            _DAILY_LOGINS_CACHE['guest_uids'].add(uid)
        else:
            _DAILY_LOGINS_CACHE['registered_uids'].add(uid)

        try:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            conn.execute("""
                INSERT OR IGNORE INTO daily_user_logins (date_str, user_id, is_guest, username, last_seen)
                VALUES (?, ?, ?, ?, ?)
            """, (today_str, uid, is_guest, username or '', now_ts))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[track_daily_login] Insert error: {e}")

def get_daily_login_counts():
    chicago_now = datetime.datetime.now(DAILY_TZ)
    today_str = chicago_now.strftime('%Y-%m-%d')

    if 'room_manager' in globals() and hasattr(room_manager, 'user_presence'):
        try:
            with room_manager.lock:
                now = time.time()
                active_uids = [uid for uid, ts in room_manager.user_presence.items() if (now - ts) < 180]
            for uid_str in active_uids:
                try:
                    track_daily_login(int(uid_str))
                except Exception:
                    pass
        except Exception as e:
            print(f"[get_daily_login_counts] room_manager sync error: {e}")

    with _DAILY_LOGINS_LOCK:
        if _DAILY_LOGINS_CACHE['date'] != today_str:
            _DAILY_LOGINS_CACHE['date'] = today_str
            _DAILY_LOGINS_CACHE['registered_uids'] = set()
            _DAILY_LOGINS_CACHE['guest_uids'] = set()
            try:
                conn = sqlite3.connect(DB_PATH, timeout=10)
                init_daily_logins_db(conn)
                cur = conn.execute("SELECT user_id, is_guest FROM daily_user_logins WHERE date_str = ?", (today_str,))
                for r_uid, r_is_guest in cur.fetchall():
                    if r_is_guest:
                        _DAILY_LOGINS_CACHE['guest_uids'].add(r_uid)
                    else:
                        _DAILY_LOGINS_CACHE['registered_uids'].add(r_uid)
                conn.close()
            except Exception as e:
                print(f"[get_daily_login_counts] Cache load error: {e}")

        reg_count = len(_DAILY_LOGINS_CACHE['registered_uids'])
        guest_count = len(_DAILY_LOGINS_CACHE['guest_uids'])

    return reg_count, guest_count

_last_visited_touch_cache = {}

def touch_user_last_visited(user_id):
    if not user_id:
        return
    now = time.time()
    track_daily_login(user_id)
    last_touch = _last_visited_touch_cache.get(str(user_id), 0)
    if now - last_touch > 30: # Throttled to at most once per 30s per user
        _last_visited_touch_cache[str(user_id)] = now
        try:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            conn.execute('UPDATE users SET last_visited = CURRENT_TIMESTAMP WHERE id = ?', (user_id,))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[LastVisited] Error touching last_visited for user {user_id}: {e}")

_PROFILE_CACHE = {}
_PROFILE_CACHE_TTL = 120.0  # 120s cache TTL for heavy full profile calculations

def invalidate_profile_cache(username):
    """Remove all cached period entries for username from _PROFILE_CACHE."""
    if not username:
        return
    uname_l = username.lower()
    for k in [k for k in list(_PROFILE_CACHE.keys()) if isinstance(k, tuple) and k[0] == uname_l]:
        _PROFILE_CACHE.pop(k, None)

_HEAVY_MINI_PROFILE_KEYS = ('recent_rounds', 'best_words_rounds', 'best_words', 'exceptional_rounds', 'config_ratings')

@app.route('/api/profile/mini/<username>', methods=['GET'])
def get_mini_profile(username):
    """Mini profile endpoint returning lightweight public profile data (skips synchronous DB presence writes and heavy arrays)."""
    return get_public_profile(username, skip_presence_writes=True, mini_only=True)

@app.route('/api/profile/<username>', methods=['GET'])
def get_public_profile(username, skip_presence_writes=False, mini_only=False):
    period = request.args.get('period', 'all').lower()
    cache_key = (username.lower(), period)
    now_ts = time.time()
    if cache_key in _PROFILE_CACHE:
        cached_data, cached_at = _PROFILE_CACHE[cache_key]
        if now_ts - cached_at < _PROFILE_CACHE_TTL:
            target_uid = cached_data.get('user_id', 0)
            session_info = room_manager.find_user_session(target_uid) if target_uid else None
            cached_data['status'] = {
                'is_online': session_info['is_online'] if session_info else False,
                'current_room': session_info['room_id'] if session_info else None,
                'session': session_info
            }
            if mini_only:
                return jsonify({k: v for k, v in cached_data.items() if k not in _HEAVY_MINI_PROFILE_KEYS})
            return jsonify(cached_data)

    if 'user_id' in session and not skip_presence_writes:
        room_manager.update_presence(session['user_id'])
        touch_user_last_visited(session['user_id'])
        track_daily_login(session['user_id'], username=session.get('username'), is_guest=session.get('is_guest'))
    conn = sqlite3.connect(DB_PATH, timeout=30)
    cursor = conn.execute('''
        SELECT id, username, rating, games_played, avatar_url, country_flag, 
               full_name, age, gender, location, quote, description, proof_url, wins,
               max_pe, avg_pe, pe_count, created_at, last_visited, timezone, COALESCE(total_points, 0),
               COALESCE(input_mouse_count, 0), COALESCE(input_keyboard_count, 0), COALESCE(input_touch_count, 0)
        FROM users WHERE username = ? COLLATE NOCASE
    ''', (username,))
    user = cursor.fetchone()
    
    if not user:
        conn.close()
        return jsonify({'error': 'User not found'}), 404

    # Touch visited timestamp for target user if they match logged in user
    if 'user_id' in session and session['user_id'] == user[0]:
        touch_user_last_visited(user[0])

    user_id = user[0]

    # Input Method Breakdown Calculation
    mouse_cnt = user[21] if len(user) > 21 and user[21] is not None else 0
    keyboard_cnt = user[22] if len(user) > 22 and user[22] is not None else 0
    touch_cnt = user[23] if len(user) > 23 and user[23] is not None else 0
    tot_input_words = mouse_cnt + keyboard_cnt + touch_cnt

    if tot_input_words > 0:
        mouse_pct = round((mouse_cnt / tot_input_words) * 100)
        keyboard_pct = round((keyboard_cnt / tot_input_words) * 100)
        touch_pct = round((touch_cnt / tot_input_words) * 100)

        diff = 100 - (mouse_pct + keyboard_pct + touch_pct)
        if diff != 0:
            top_k = max([('mouse', mouse_cnt), ('keyboard', keyboard_cnt), ('touch', touch_cnt)], key=lambda x: x[1])[0]
            if top_k == 'mouse': mouse_pct += diff
            elif top_k == 'keyboard': keyboard_pct += diff
            elif top_k == 'touch': touch_pct += diff

        parts = []
        if mouse_pct > 0: parts.append(f"🖱️ {mouse_pct}%")
        if touch_pct > 0: parts.append(f"📱 {touch_pct}%")
        if keyboard_pct > 0: parts.append(f"⌨️ {keyboard_pct}%")
        summary_text = " · ".join(parts) if parts else "No data yet"
    else:
        mouse_pct = 0
        keyboard_pct = 0
        touch_pct = 0
        summary_text = "No data yet"

    input_methods_payload = {
        'mouse_pct': mouse_pct,
        'keyboard_pct': keyboard_pct,
        'touch_pct': touch_pct,
        'mouse_count': mouse_cnt,
        'keyboard_count': keyboard_cnt,
        'touch_count': touch_cnt,
        'total_words': tot_input_words,
        'summary_text': summary_text
    }

    # Forum Posts Count (permanent lifetime count that never decreases when threads fall out of the conveyor belt)
    forum_posts_count = 0
    try:
        cursor_fp = conn.execute('''
            SELECT MAX(
                COALESCE(u.total_forum_posts, 0),
                (SELECT COUNT(*) FROM forum_posts WHERE user_id = u.id) +
                (SELECT COUNT(*) FROM forum_comments WHERE user_id = u.id)
            )
            FROM users u WHERE u.id = ?
        ''', (user_id,))
        fp_row = cursor_fp.fetchone()
        forum_posts_count = fp_row[0] if fp_row and fp_row[0] is not None else 0
    except Exception as e:
        print(f"[Profile] Error fetching forum posts count for user {user_id}: {e}")
        forum_posts_count = 0

    # Query allow_pm setting for target user
    pm_setting_row = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'allow_pm'", (user_id,)).fetchone()
    allow_pm = True
    if pm_setting_row:
        val = str(pm_setting_row[0]).lower()
        if val in ('false', '0', 'off'):
            allow_pm = False

    user_tz = user[19]
    if not user_tz or user_tz == 'auto':
        tz_setting_row = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'timezone'", (user_id,)).fetchone()
        if tz_setting_row and tz_setting_row[0]:
            user_tz = tz_setting_row[0]
            try:
                conn.execute("UPDATE users SET timezone = ? WHERE id = ?", (user_tz, user_id))
                conn.commit()
            except Exception:
                pass

    period = request.args.get('period', 'all').lower()
    
    # Calculate Chicago local time boundaries
    chicago_tz = DAILY_TZ
    chicago_now = datetime.datetime.now(chicago_tz)
    chicago_today_str = chicago_now.strftime('%Y-%m-%d')
    chicago_week_ago_str = (chicago_now - datetime.timedelta(days=7)).strftime('%Y-%m-%d %H:%M:%S')
    chicago_month_ago_str = (chicago_now - datetime.timedelta(days=30)).strftime('%Y-%m-%d %H:%M:%S')
    chicago_year_ago_str = (chicago_now - datetime.timedelta(days=365)).strftime('%Y-%m-%d %H:%M:%S')

    time_filter = ""
    if period == 'day':
        time_filter = f"AND date(timestamp) = '{chicago_today_str}'"
    elif period == 'week':
        time_filter = f"AND timestamp >= '{chicago_week_ago_str}'"
    elif period == 'month':
        time_filter = f"AND timestamp >= '{chicago_month_ago_str}'"
    elif period == 'year':
        time_filter = f"AND timestamp >= '{chicago_year_ago_str}'"

    # Get config-specific ratings (Current ratings are ALWAYS current/lifetime)
    cursor = conn.execute('SELECT config_key, rating FROM user_ratings WHERE user_id = ?', (user_id,))
    config_ratings = {row[0]: row[1] for row in cursor.fetchall()}

    # Get matching rounds for calculations (Excluding 24h rounds with duration >= 7200 and Subanagrams)
    cursor_all = conn.execute(f'''
        SELECT room_id, game_type, round_number, board_json, words_json, total_score, 
               round_start_time, round_duration, timestamp, user_rating, performance_ratio, id,
               wpm, total_words_avail, board_dimensions, board_format
        FROM round_history
        WHERE user_id = ? 
          AND (round_duration IS NULL OR round_duration < 7200)
          AND (game_type IS NULL OR (game_type != 'subanagrams' AND game_type != '24h'))
          AND (room_id IS NULL OR (room_id NOT LIKE '%24h%' AND room_id NOT LIKE '%86400%'))
          AND total_score > 0 {time_filter}
        ORDER BY timestamp DESC, id DESC
    ''', (user_id,))
    all_rows = cursor_all.fetchall()
    
    # Filter and Deduplicate (Ensure all distinct rounds are included)
    seen_rounds = set()
    clean_rows = []
    for r in all_rows:
        g_id, wjson = r[11], r[4]
        if g_id in seen_rounds: continue
        try:
            if wjson == '[]' or not json.loads(wjson): continue
        except: continue
        seen_rounds.add(g_id)
        clean_rows.append(r)

    # Batch fetch all room entries in a single query to eliminate N+1 database queries
    room_entries_map = {}
    if clean_rows:
        # Extract unique room_id, round_number, timestamp tuples
        unique_round_keys = list(set((r[0], r[2], r[8]) for r in clean_rows))
        # Batch query matching room participants
        room_ids = list(set(k[0] for k in unique_round_keys))
        if room_ids:
            # Query in chunks of 500 room_ids if needed
            all_participants = []
            for i in range(0, len(room_ids), 500):
                chunk = room_ids[i:i+500]
                placeholders = ','.join(['?'] * len(chunk))
                cursor_part = conn.execute(f'''
                    SELECT rh.room_id, rh.round_number, rh.timestamp, rh.total_score, rh.user_rating, COALESCE(u.username, 'Guest')
                    FROM round_history rh
                    LEFT JOIN users u ON rh.user_id = u.id
                    WHERE rh.room_id IN ({placeholders})
                ''', chunk)
                all_participants.extend(cursor_part.fetchall())
                
            for p_row in all_participants:
                r_key = (p_row[0], p_row[1], p_row[2])
                if r_key not in room_entries_map:
                    room_entries_map[r_key] = []
                room_entries_map[r_key].append((p_row[3], p_row[4], p_row[5]))

    # helper to process a row
    def process_round_row(row):
        room_id, gtype, rnum, bjson, wjson, score, rstart, rdur, ts, urat, pe_ratio, g_id, wpm, twa, saved_dims, b_fmt = row
        r_entries = room_entries_map.get((room_id, rnum, ts), [])
        if not pe_ratio or pe_ratio <= 0.0:
            if len(r_entries) > 1:
                r_score_sum = sum(e[0] for e in r_entries)
                r_rating_sum = sum(e[1] for e in r_entries)
                if r_rating_sum > 0:
                    expected = (urat / r_rating_sum) * r_score_sum
                    pe_ratio = round(score / expected, 2) if expected > 0 else 1.0
                else:
                    pe_ratio = round(score / (r_score_sum / len(r_entries)), 2) if r_score_sum > 0 else 1.0
            else:
                pe_ratio = 1.0
        perf_val = int(round(pe_ratio * 100)) if pe_ratio else 100
        words = json.loads(wjson)
        valid_words = [w for w in words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))] if isinstance(words, list) else []
        num_words = len(valid_words)
        top_word = "-"
        if num_words > 0:
            best_w_obj = max(valid_words, key=lambda x: (x.get('points', 0) if isinstance(x, dict) else 0))
            top_word = best_w_obj.get('word', '-') if isinstance(best_w_obj, dict) else str(best_w_obj)
        avg_len = round(sum(len(str(w.get('word', ''))) for w in valid_words if isinstance(w, dict))/num_words, 1) if num_words > 0 else 0
        room_strength = sum(e[1] for e in r_entries) if r_entries else urat
        board = json.loads(bjson)
        
        # Use saved dimensions if available, otherwise calculate fallback
        if saved_dims:
            dims = saved_dims
        elif gtype == '3d':
            dims = '3x3x3'
        else:
            dims = f"{len(board)}x{len(board[0])}" if board else "4x4"
            
        return {
            'game_id': g_id, 'room_id': room_id, 'game_type': gtype, 'round_number': rnum,
            'board': board, 'dimensions': dims, 'words': words, 'num_words': num_words,
            'top_word': top_word, 'avg_len': avg_len, 'total_score': score,
            'performance_value': perf_val, 'room_strength': room_strength,
            'round_start_time': rstart, 'round_duration': rdur, 'timestamp': format_chicago_to_utc(ts),
            'wpm': wpm or 0, 'total_words_avail': twa or 0,
            'board_format': b_fmt or 'Normal',
            'all_players': sorted([{'username': e[2], 'score': e[0], 'rating': e[1]} for e in r_entries], key=lambda x: x['score'], reverse=True)
        }

    processed_all = [process_round_row(r) for r in clean_rows]

    # Multiplayer qualifying rounds rule:
    # If the number of people playing in a room, including themselves, is greater than or equal to 2,
    # record the rounds in WIN RATE, PT SUM, WORDS FOUND, and GAMES.
    multiplayer_rounds = [p for p in processed_all if len(p.get('all_players', [])) >= 2 and p.get('total_score', 0) > 0]
    games_played_period = len(multiplayer_rounds)
    pt_sum_period = sum(p['total_score'] for p in multiplayer_rounds)
    wins_period = sum(1 for p in multiplayer_rounds if p['all_players'] and p['total_score'] >= p['all_players'][0]['score'])
    total_words_count = sum(p.get('num_words', 0) for p in multiplayer_rounds)

    # TOP 10 RATE rule:
    # If the number of players is greater than or equal to 20, and if the room is ACCUMULATIVE, include TOP 10 RATE.
    # TOP 10 RATE simply means the user scored within the top 10 placements (placement <= 10).
    top_10_rounds = [
        p for p in processed_all
        if str(p.get('game_type', '')).lower() == 'accumulative' and len(p.get('all_players', [])) >= 20 and p.get('total_score', 0) > 0
    ]
    top_10_games = len(top_10_rounds)
    top_10_finishes = 0
    for p in top_10_rounds:
        # Placement is 1 + number of players who scored strictly higher
        placement = 1 + sum(1 for pl in p['all_players'] if pl.get('score', 0) > p['total_score'])
        if placement <= 10:
            top_10_finishes += 1

    top_10_rate = round((top_10_finishes / top_10_games) * 100, 1) if top_10_games > 0 else None
    
    # Config Stats (Averages for the period)
    config_stats = {}
    for cfg_key, rating in config_ratings.items():
        try:
            gtype, dims, dur = cfg_key.split('|')
            if int(dur) >= 7200 or gtype in ('subanagrams', '24h'):
                continue
            matching = [p for p in processed_all if p['game_type'] == gtype and p['dimensions'] == dims and p['round_duration'] == int(dur)]
            # Multiplayer only for games_played, wins, point_sum
            matching_multi = [p for p in matching if len(p.get('all_players', [])) >= 2]
            matching_standard = [p for p in matching_multi if 'valued' not in str(p.get('board_format', '')).lower()]
            matching_valid = [p for p in matching if p.get('total_words_avail', 0) > 0]
            avg_pct_found = round(sum(p['num_words'] / p['total_words_avail'] * 100 for p in matching_valid) / len(matching_valid), 1) if matching_valid else 0
            max_pct_found = round(max([p['num_words'] / p['total_words_avail'] * 100 for p in matching_valid]) if matching_valid else 0, 1)

            time_spent = sum(int(p.get('round_duration') or 0) for p in matching)

            config_stats[cfg_key] = {
                'rating': rating,
                'games_played': len(matching_multi),
                'wins': sum(1 for p in matching_multi if p['all_players'] and p['total_score'] >= p['all_players'][0]['score']),
                'point_sum': sum(p['total_score'] for p in matching_standard),
                'avg_pct_found': avg_pct_found,
                'max_pct_found': max_pct_found,
                'avg_score': round(sum(p['total_score'] for p in matching_standard) / len(matching_standard), 1) if matching_standard else 0,
                'avg_words': round(sum(p['num_words'] for p in matching) / len(matching), 1) if matching else 0,
                'avg_perf': round(sum(p['performance_value'] for p in matching) / len(matching), 1) if matching else 0,
                'time_spent': time_spent
            }
        except Exception as e:
            print(f"[Profile] Error calculating config stats for {cfg_key}: {e}")
            config_stats[cfg_key] = {
                'rating': rating,
                'games_played': 0,
                'wins': 0,
                'point_sum': 0,
                'avg_pct_found': 0,
                'max_pct_found': 0,
                'avg_score': 0,
                'avg_words': 0,
                'avg_perf': 0,
                'time_spent': 0
            }

    # Period-specific AVG WPM
    wpm_games = [p['wpm'] for p in processed_all if p['total_words_avail'] >= 50 and p['wpm'] > 0]
    avg_wpm = round(sum(wpm_games) / len(wpm_games), 1) if wpm_games else 0

    # Best Score in Period (Strictly exclude Valued Letters)
    standard_rounds = [p for p in processed_all if 'valued' not in str(p.get('board_format', '')).lower()]
    best_score_period = max([p['total_score'] for p in standard_rounds]) if standard_rounds else 0

    # Sort recent and exceptional
    recent_rounds = sorted(processed_all, key=lambda x: x['timestamp'], reverse=True)[:50]
    exceptional_rounds = sorted([p for p in processed_all if p['performance_value'] >= 200],
                               key=lambda x: x['timestamp'], reverse=True)[:50]
    dynamic_max_pe = max([p['performance_value'] for p in processed_all]) if processed_all else 0

    # Calculate Best Words (Good finds relative to what the user normally finds)
    unique_csw = getattr(word_validator, 'unique_csw_words', set())
    all_user_word_lengths = []
    user_words_pool = []
    for p in standard_rounds:
        r_words = p.get('words', [])
        for w in r_words:
            if isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0):
                continue
            w_text = w.get('word', '').upper() if isinstance(w, dict) else str(w).upper()
            if not w_text or len(w_text) < 3:
                continue
            if not is_word_in_any_dict(w_text):
                continue
            all_user_word_lengths.append(len(w_text))
            base_pts = calculate_word_score(w_text, bonus_word=None, board_format=p.get('board_format', 'Normal'))
            user_words_pool.append({
                'word': w_text,
                'points': base_pts,
                'length': len(w_text),
                'room_id': p.get('room_id'),
                'round_number': p.get('round_number'),
                'game_id': p.get('game_id'),
                'timestamp': p.get('timestamp'),
                'game_type': p.get('game_type'),
                'dimensions': p.get('dimensions')
            })

    # Determine user's typical length baseline
    if all_user_word_lengths:
        sorted_lens = sorted(all_user_word_lengths)
        n_words = len(sorted_lens)
        p90_len = sorted_lens[int(n_words * 0.90)]
        eight_plus_count = sum(1 for l in sorted_lens if l >= 8)
        eight_plus_ratio = eight_plus_count / n_words
        commonly_finds_8 = (p90_len >= 8) or (eight_plus_count >= 10 and eight_plus_ratio >= 0.05)
    else:
        commonly_finds_8 = False

    # Filter for good finds relative to player baseline
    qualified_words = {}
    for item in user_words_pool:
        w_text = item['word']
        w_len = item['length']
        w_pts = item['points']
        
        # Relative Good Find qualification rule:
        # If user normally gets 3, 4, 5, 6 letter words: 7L+ or 8L (like SERENADE) is a good find.
        # If user commonly finds simple 8 letter words: simple 8L words are excluded; requires 9L+ or obscure CSW word.
        if commonly_finds_8:
            is_good_find = (w_len >= 9) or (w_len == 8 and w_text in unique_csw)
        else:
            is_good_find = (w_len >= 7)

        if is_good_find:
            if w_text not in qualified_words:
                qualified_words[w_text] = item
            else:
                # Keep the latest find of this word (conveyor belt recency)
                if item['timestamp'] > qualified_words[w_text]['timestamp']:
                    qualified_words[w_text] = item
                elif item['timestamp'] == qualified_words[w_text]['timestamp'] and item['points'] > qualified_words[w_text]['points']:
                    qualified_words[w_text] = item

    # If user has no words qualifying under the threshold yet, provide top base-point finds as fallback
    if not qualified_words and user_words_pool:
        for item in user_words_pool:
            w_text = item['word']
            if w_text not in qualified_words:
                qualified_words[w_text] = item
            else:
                if item['timestamp'] > qualified_words[w_text]['timestamp']:
                    qualified_words[w_text] = item

    # Conveyor belt: newest entries at the top, oldest entries at the bottom fall out
    profile_best_words = sorted(
        qualified_words.values(),
        key=lambda x: (x['timestamp'], x['points'], x['length']),
        reverse=True
    )[:200]

    best_word_game_ids = {w['game_id'] for w in profile_best_words if w.get('game_id')}
    best_words_rounds = [p for p in standard_rounds if p['game_id'] in best_word_game_ids]

    conn.close()
    session_info = room_manager.find_user_session(user[0])
        
    result_data = {
        'user_id': user[0],
        'username': user[1],
        'rating': user[2],
        'games_played': games_played_period, # PER-PERIOD (multiplayer >= 2)
        'wins': wins_period,                 # PER-PERIOD (multiplayer >= 2)
        'total_words': total_words_count,   # PER-PERIOD (all rooms)
        'pt_sum': pt_sum_period,             # PER-PERIOD (multiplayer >= 2)
        'best_score': best_score_period,     # PER-PERIOD
        'top_10_rate': top_10_rate,          # PER-PERIOD (accumulative >= 20)
        'top_10_count': top_10_finishes,
        'top_10_games': top_10_games,
        'avg_wpm_300': avg_wpm,              # PER-PERIOD (already was)
        'avatar_url': user[4],
        'country_flag': user[5] or '🏳️',
        'full_name': user[6] or '-',
        'age': user[7] or '-',
        'gender': user[8] or '-',
        'location': user[9] or '-',
        'quote': user[10] or 'Enter a personal quote',
        'description': user[11] or 'Add a detailed description about yourself...',
        'proof_url': user[12],
        'max_pe': dynamic_max_pe,
        'avg_pe': round(user[15], 2) if user[15] else 0.0,
        'created_at': user[17],
        'last_visited': user[18] or user[17],
        'timezone': user_tz or 'auto',
        'allow_pm': allow_pm,
        'forum_posts_count': forum_posts_count,
        'input_methods': input_methods_payload,
        'input_method_summary': summary_text,
        'recent_rounds': recent_rounds,
        'exceptional_rounds': exceptional_rounds,
        'best_words': profile_best_words,
        'best_words_rounds': best_words_rounds,
        'config_ratings': config_stats,
        'status': {
            'is_online': session_info['is_online'] if session_info else False,
            'current_room': session_info['room_id'] if session_info else None,
            'session': session_info
        }
    }
    _PROFILE_CACHE[cache_key] = (result_data, now_ts)
    if mini_only:
        return jsonify({k: v for k, v in result_data.items() if k not in _HEAVY_MINI_PROFILE_KEYS})
    return jsonify(result_data)

@app.route('/api/profile/<username>/achievements/<game_type>/<board_dimensions>/<int:time_limit>', methods=['GET'])
def get_room_achievements(username, game_type, board_dimensions, time_limit):
    """Fetch personal achievements and stats for a specific user and room configuration"""
    # 24h rooms and Multiplayer Subanagrams do not record achievements
    if time_limit >= 7200 or game_type == 'subanagrams':
        return jsonify({
            'username': username,
            'rating': 1200,
            'global_stats': {
                "high_score": 0, "max_words": 0, "longest_word": "", 
                "best_word": {"word": "", "points": 0},
                "games_played": 0, "total_score": 0, "total_words": 0, "wins": 0,
                "win_rate": 0.0
            },
            'stats': None,
            'message': 'Achievements are not recorded for 24h rooms or Multiplayer Subanagrams.'
        })

    import json
    from flask import request
    period = request.args.get('period', 'all').lower()
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    cursor = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (username,))
    user = cursor.fetchone()
    if not user:
        conn.close()
        return jsonify({'error': 'User not found'}), 404
    
    user_id = user[0]
    config_key = f"{game_type}|{board_dimensions}|{time_limit}"
    
    canonical_game_types = [game_type]
    if game_type in ('classic', 'accumulative'):
        canonical_game_types = ['classic', 'accumulative']
    elif game_type in ('3d', 'cube'):
        canonical_game_types = ['3d', 'cube']

    placeholders = ','.join(['?'] * len(canonical_game_types))

    # 1. Get Matching Rounds (using canonical game types and board_dimensions)
    query_all = f'''
        SELECT words_json, total_score, timestamp, room_id, round_number, board_json, id, user_rating, board_dimensions, total_words_avail, board_format
        FROM round_history
        WHERE user_id = ? AND game_type IN ({placeholders}) AND board_dimensions = ? AND round_duration = ? AND total_score > 0
        ORDER BY timestamp DESC, id DESC
    '''
    cursor_all = conn.execute(query_all, (user_id, *canonical_game_types, board_dimensions, time_limit))
    global_matching = cursor_all.fetchall()
    
    # Calculate lifetime wins (where user's total_score equals the maximum total_score among >=2 participants in that round)
    query_wins = f'''
        SELECT COUNT(*)
        FROM round_history my_rh
        WHERE my_rh.user_id = ?
          AND my_rh.game_type IN ({placeholders})
          AND my_rh.board_dimensions = ?
          AND my_rh.round_duration = ?
          AND my_rh.total_score > 0
          AND (
              SELECT COUNT(*)
              FROM round_history rh
              WHERE rh.room_id = my_rh.room_id
                AND rh.round_number = my_rh.round_number
                AND rh.timestamp = my_rh.timestamp
          ) >= 2
          AND my_rh.total_score = (
              SELECT MAX(rh.total_score)
              FROM round_history rh
              WHERE rh.room_id = my_rh.room_id
                AND rh.round_number = my_rh.round_number
                AND rh.timestamp = my_rh.timestamp
          )
    '''
    cursor_wins = conn.execute(query_wins, (user_id, *canonical_game_types, board_dimensions, time_limit))
    wins_row = cursor_wins.fetchone()
    lifetime_wins = wins_row[0] if wins_row else 0

    # Calculate lifetime Point Sum & qualifying multiplayer Games Played (>= 2 participants) matching Profile
    query_pt_sum = f'''
        SELECT COALESCE(SUM(my_rh.total_score), 0), COUNT(*)
        FROM round_history my_rh
        WHERE my_rh.user_id = ?
          AND my_rh.game_type IN ({placeholders})
          AND my_rh.board_dimensions = ?
          AND my_rh.round_duration = ?
          AND my_rh.total_score > 0
          AND (
              SELECT COUNT(*)
              FROM round_history rh
              WHERE rh.room_id = my_rh.room_id
                AND rh.round_number = my_rh.round_number
                AND rh.timestamp = my_rh.timestamp
          ) >= 2
    '''
    cursor_pt_sum = conn.execute(query_pt_sum, (user_id, *canonical_game_types, board_dimensions, time_limit))
    pt_sum_row = cursor_pt_sum.fetchone()
    lifetime_pt_sum = int(pt_sum_row[0] or 0) if pt_sum_row else 0
    lifetime_mp_games = int(pt_sum_row[1] or 0) if pt_sum_row else 0

    # Calculate Global Best (All-Time) - Strictly exclude Valued Letters from high score and best word records
    global_stats = {
        "high_score": 0, "max_words": 0, "longest_word": "", 
        "best_word": {"word": "", "points": 0},
        "games_played": lifetime_mp_games, "total_score": lifetime_pt_sum, "total_words": 0, "wins": lifetime_wins,
        "win_rate": round((lifetime_wins / lifetime_mp_games) * 100, 1) if lifetime_mp_games else 0.0
    }
    
    for row in global_matching:
        try:
            raw_words = json.loads(row[0])
            words = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))] if isinstance(raw_words, list) else []
            score = row[1]
            b_fmt = row[10] if len(row) > 10 else 'Normal'
            is_valued = 'valued' in str(b_fmt).lower()

            if not is_valued:
                if score > global_stats["high_score"]: global_stats["high_score"] = score
                for w in words:
                    w_text = w.get('word', '') if isinstance(w, dict) else str(w)
                    base_pts = calculate_word_score(w_text, bonus_word=None, board_format=b_fmt)
                    if base_pts > global_stats["best_word"]["points"]:
                        global_stats["best_word"] = {"word": w_text, "points": base_pts}

            global_stats["total_words"] += len(words)
            if len(words) > global_stats["max_words"]: global_stats["max_words"] = len(words)
            for w in words:
                w_text = w.get('word', '') if isinstance(w, dict) else str(w)
                if len(w_text) > len(global_stats["longest_word"]): global_stats["longest_word"] = w_text
        except: continue

    # 2. Filter by Period for the lists - Enforce Calendar Day logic
    chicago_tz = DAILY_TZ
    chicago_now = datetime.datetime.now(chicago_tz)
    chicago_today_str = chicago_now.strftime('%Y-%m-%d')
    chicago_week_ago_str = (chicago_now - datetime.timedelta(days=7)).strftime('%Y-%m-%d %H:%M:%S')
    chicago_month_ago_str = (chicago_now - datetime.timedelta(days=30)).strftime('%Y-%m-%d %H:%M:%S')
    chicago_year_ago_str = (chicago_now - datetime.timedelta(days=365)).strftime('%Y-%m-%d %H:%M:%S')

    time_filter = ""
    if period == 'day':
        time_filter = f"AND date(timestamp) = '{chicago_today_str}'"
    elif period == 'week':
        time_filter = f"AND timestamp >= '{chicago_week_ago_str}'"
    elif period == 'month':
        time_filter = f"AND timestamp >= '{chicago_month_ago_str}'"
    elif period == 'year':
        time_filter = f"AND timestamp >= '{chicago_year_ago_str}'"
        
    if period == 'all':
        period_rows = global_matching
    else:
        query = f'''
            SELECT words_json, total_score, timestamp, room_id, round_number, board_json, id, user_rating, board_dimensions, total_words_avail, board_format
            FROM round_history
            WHERE user_id = ? AND game_type IN ({placeholders}) AND board_dimensions = ? AND round_duration = ? AND total_score > 0 {time_filter}
            ORDER BY timestamp DESC, id DESC
        '''
        cursor = conn.execute(query, (user_id, *canonical_game_types, board_dimensions, time_limit))
        period_rows = cursor.fetchall()
    
    # Only count rounds where the player actually scored points (> 0)
    period_matching = [r for r in period_rows if r[1] > 0]

    if not period_matching and period != 'all':
        conn.close()
        return jsonify({'username': username, 'rating': 1200, 'global_stats': global_stats, 'stats': None})

    # Ensure CSW validator is loaded once outside the loop
    word_validator.ensure_csw_loaded()
    unique_csw = getattr(word_validator, 'unique_csw_words', set())

    # Calculations for Period
    performance_list = []
    all_period_words = []
    period_wins = 0
    total_period_score = 0
    total_period_words = 0
    
    seen_rounds = set()
    
    for row in period_matching:
        raw_words = json.loads(row[0])
        words = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))] if isinstance(raw_words, list) else []
        my_score = row[1]
        ts = row[2]
        r_id = row[3]
        r_num = row[4]
        g_id = row[6]
        b_fmt = row[10] if len(row) > 10 else 'Normal'
        is_valued = 'valued' in str(b_fmt).lower()
        
        # User Request: Filter out 0 points or 0 words, AND Deduplicate
        if my_score <= 0 or len(words) == 0:
            continue
            
        round_key = g_id
        if round_key in seen_rounds:
            continue
        seen_rounds.add(round_key)
        
        if not is_valued:
            total_period_score += my_score
            for w in words:
                w_copy = dict(w) if isinstance(w, dict) else {'word': str(w)}
                w_copy.update({'timestamp': format_chicago_to_utc(ts), 'room_id': r_id, 'round_number': r_num, 'game_id': g_id})
                all_period_words.append(w_copy)
        total_period_words += len(words)

        # Context fetch
        cursor_room = conn.execute('''
            SELECT rh.total_score, rh.user_rating, u.username
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE rh.room_id = ? AND rh.round_number = ? AND rh.timestamp = ?
        ''', (r_id, r_num, ts))
        room_entries = cursor_room.fetchall()
        
        max_s = max(e[0] for e in room_entries) if room_entries else 0
        is_win = (len(room_entries) >= 2 and my_score == max_s and max_s > 0)
        if is_win: period_wins += 1
        # Calculate Performance Efficiency (PE) using Rating-Based Expected Share
        # FAQ: "Expected Score... based on your current rating relative to your opponents"
        
        room_total_score = sum(e[0] for e in room_entries)
        room_total_rating = sum(e[1] for e in room_entries)
        
        # Find my rating from the room entries (to ensure we use the rating AT THAT TIME)
        my_avg_entry = next((e for e in room_entries if e[2] == username), None)
        # Fallback if username not found (shouldn't happen)
        my_rating_at_time = my_avg_entry[1] if my_avg_entry else 1200
        
        expected_score = 0
        if room_total_rating > 0:
            expected_share = my_rating_at_time / room_total_rating
            expected_score = expected_share * room_total_score
        else:
            # Fallback for unrated/guest rooms
            expected_score = room_total_score / len(room_entries) if room_entries else 0

        # Ratio = Actual / Expected
        ratio = round(my_score / expected_score, 2) if expected_score > 0 else 1.0
        
        avg_room_score = room_total_score / len(room_entries) if room_entries else 0 # Keep for data if needed
        
        perf_val = int(ratio * 100) # Simple metric for UI

        num_words = len(words) if isinstance(words, list) else 0
        top_word = "-"
        if num_words > 0:
            best_w_obj = max(words, key=lambda x: x.get('points', 0)) if words else {}
            top_word = best_w_obj.get('word', '-') if isinstance(best_w_obj, dict) else "-"
        
        avg_l = 0
        if num_words > 0:
            total_l = sum(len(str(w.get('word', ''))) for w in words if isinstance(w, dict))
            avg_l = round(total_l / num_words, 1)
        twa = row[9] if len(row) > 9 else 0
        pct_found = round(num_words / twa * 100, 1) if twa > 0 else 0
        import tally_divisions as td
        if td.is_tally_divisions_enabled():
            obscure_count = sum(1 for w in words if isinstance(w, dict) and td.is_word_hard_by_tally(w.get('word', ''))) if words else 0
        else:
            obscure_count = sum(1 for w in words if isinstance(w, dict) and w.get('word', '').upper() in unique_csw) if words else 0
        processed = {
            'game_id': g_id, 'room_id': r_id, 'round_number': r_num, 'timestamp': format_chicago_to_utc(ts),
            'total_score': my_score, 'num_words': len(words), 'is_win': is_win,
            'avg_len': avg_l,
            'ratio': ratio, 'performance_value': perf_val,
            'top_word': top_word,
            'all_players': room_entries,
            'words': words,
            'board': json.loads(row[5]),
            'board_format': b_fmt,
            'pct_found': pct_found,
            'obscure_count': obscure_count
        }
        performance_list.append(processed)

    # Exceptional: by Timestamp DESC (Ratio >= 2.0 — double the typical word count for that board)
    exceptional = sorted([r for r in performance_list if r['ratio'] >= 2.0], key=lambda x: x['timestamp'], reverse=True)[:50]
    
    # Winning: by Timestamp DESC
    winning = sorted([r for r in performance_list if r['is_win']], key=lambda x: x['timestamp'], reverse=True)[:50]
    
    # Best Scores: Score DESC, then Timestamp DESC (Strictly exclude Valued Letters)
    best_scores = sorted([r for r in performance_list if 'valued' not in str(r.get('board_format', '')).lower()], key=lambda x: (int(x['total_score']), x['timestamp']), reverse=True)[:50]
    
    # Best Word Counts: Count DESC, then Timestamp DESC
    best_counts = sorted(performance_list, key=lambda x: (int(x['num_words']), x['timestamp']), reverse=True)[:50]
    
    # Games Played: Timestamp DESC (True Recency)
    recent = sorted(performance_list, key=lambda x: x['timestamp'], reverse=True)[:50] 
    
    # Best Words: Points DESC (Unique words only, standard scoring, strictly excluding bonus word additions)
    unique_csw = getattr(word_validator, 'unique_csw_words', set())
    unique_words = {}
    all_lens = []
    for w in all_period_words:
        word_text = (w.get('word') or '').upper() if isinstance(w, dict) else str(w).upper()
        if not word_text or len(word_text) < 3:
            continue
        if isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0):
            continue
        if not is_word_in_any_dict(word_text):
            continue
        base_points = calculate_word_score(word_text, bonus_word=None, board_format='Normal')
        all_lens.append(len(word_text))
        if word_text not in unique_words or base_points >= unique_words[word_text]['points']:
            unique_words[word_text] = {
                'word': word_text, 
                'points': base_points, 
                'timestamp': w.get('timestamp'), 
                'game_id': w.get('game_id'),
                'room_id': w.get('room_id'),
                'round_number': w.get('round_number')
            }
    
    unique_word_list = list(unique_words.values())
    if all_lens:
        sorted_lens = sorted(all_lens)
        n_l = len(sorted_lens)
        p90_l = sorted_lens[int(n_l * 0.90)]
        eight_plus_cnt = sum(1 for l in sorted_lens if l >= 8)
        commonly_8 = (p90_l >= 8) or (eight_plus_cnt >= 5 and (eight_plus_cnt / n_l) >= 0.05)
    else:
        commonly_8 = False

    def is_ach_good_find(item):
        w_t = item['word']
        w_l = len(w_t)
        if commonly_8:
            return (w_l >= 9) or (w_l == 8 and w_t in unique_csw)
        else:
            return (w_l >= 7)

    filtered_best = [x for x in unique_word_list if is_ach_good_find(x)]
    if not filtered_best:
        filtered_best = unique_word_list

    best_words = sorted(filtered_best, key=lambda x: (x['points'], x['timestamp'], len(x['word'])), reverse=True)[:200]

    # Collect round objects for best_words
    best_word_game_ids = {w['game_id'] for w in best_words if w.get('game_id')}
    best_words_rounds = [r for r in performance_list if r['game_id'] in best_word_game_ids]

    # Get config rating
    # 24-hour configurations exception: load global rating from users table
    parts = config_key.split('|')
    is_24h = (len(parts) >= 3 and int(parts[2]) >= 7200)
    if is_24h:
        cursor = conn.execute('SELECT rating FROM users WHERE id = ?', (user_id,))
        rating_row = cursor.fetchone()
        rating = rating_row[0] if rating_row else 1200
    else:
        cursor = conn.execute('SELECT rating FROM user_ratings WHERE user_id = ? AND config_key = ?', (user_id, config_key))
        rating_row = cursor.fetchone()
        rating = rating_row[0] if rating_row else 1200

    conn.close()
    
    matching_valid = [p for p in performance_list if p.get('pct_found', 0) > 0]
    avg_pct_found = round(sum(p['pct_found'] for p in matching_valid) / len(matching_valid), 1) if matching_valid else 0
    max_pct_found = round(max([p['pct_found'] for p in matching_valid]) if matching_valid else 0, 1)

    best_pcts = sorted(performance_list, key=lambda x: (x.get('pct_found', 0), x['timestamp']), reverse=True)[:50]
    best_obscure = sorted([x for x in performance_list if x.get('obscure_count', 0) > 0], key=lambda x: (x.get('obscure_count', 0), x['timestamp']), reverse=True)[:50]

    multiplayer_period_games = sum(1 for r in performance_list if len(r.get('all_players', [])) >= 2)

    return jsonify({
        'username': username,
        'rating': rating,
        'global_stats': global_stats,
        'stats': {
            'total_score': total_period_score,
            'total_words': total_period_words,
            'avg_pct_found': avg_pct_found,
            'max_pct_found': max_pct_found,
            'games_played': len(period_matching),
            'wins': period_wins,
            'win_rate': round((period_wins / multiplayer_period_games)*100, 1) if multiplayer_period_games else 0,
            'avg_score': round(total_period_score / len(period_matching)) if period_matching else 0,
            'avg_words': round(total_period_words / len(period_matching), 1) if period_matching else 0,
            'avg_perf': round(sum(r['ratio'] for r in performance_list)/len(performance_list), 2) if performance_list else 1.0,
            'avg_word_pts': round(total_period_score / total_period_words, 1) if total_period_words > 0 else 0,
            'max_pe': max([r['performance_value'] for r in performance_list]) if performance_list else 0,
            
            'exceptional_rounds': exceptional,
            'winning_rounds': winning,
            'best_scores': best_scores,
            'best_word_counts': best_counts,
            'best_pcts': best_pcts,
            'best_obscure': best_obscure,
            'recent_rounds': recent,
            'best_words': best_words,
            'best_words_rounds': best_words_rounds
        }
    })


@app.route('/api/profile/upload_avatar', methods=['POST'])
def upload_avatar():
    if 'user_id' not in session:
        return jsonify({'error': 'Not logged in'}), 401
    
    if session.get('is_guest'):
        return jsonify({'error': 'Guest accounts cannot upload avatars'}), 403
        
    client_ip = get_client_ip(request)
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(session['user_id'], client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Temporary restriction'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.\nReason: {r_text}', 'timed_out': True, 'remaining': rem_str}), 403

    if 'avatar' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['avatar']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        try:
            from werkzeug.utils import secure_filename
            import time
            
            # Read bytes for AI content moderation
            file_bytes = file.read()
            file.seek(0)
            ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'jpg'
            mime_type = 'image/jpeg' if ext in ('jpg', 'jpeg', 'jfif') else f'image/{ext}'
            
            # Run AI moderation check
            moderation_res = moderate_content(image_bytes=file_bytes, mime_type=mime_type)
            if moderation_res.get("inappropriate"):
                penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=f"Inappropriate avatar image: {moderation_res.get('reason')}")
                dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
                return jsonify({'error': f"Inappropriate content detected in avatar: {moderation_res.get('reason')}.{dur_msg}"}), 400
                
            # Generate safe filename: user_id_timestamp.ext
            new_filename = f"user_{session['user_id']}_{int(time.time())}.{ext}"
            
            # Save file
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], new_filename))
            
            # Construct URL
            avatar_url = f"/static/uploads/avatars/{new_filename}"
            
            # Update DB
            conn = sqlite3.connect(DB_PATH, timeout=30)
            # First, get old avatar to delete if exists? (Optional cleanup)
            # For now just update
            conn.execute('UPDATE users SET avatar_url = ? WHERE id = ?', (avatar_url, session['user_id']))
            conn.commit()
            conn.close()
            invalidate_profile_cache(session.get('username'))
            
            return jsonify({'success': True, 'avatar_url': avatar_url})
            
        except Exception as e:
            print(f"Upload error: {e}")
            return jsonify({'error': 'Upload failed'}), 500
            
    return jsonify({'error': 'Invalid file type'}), 400

# Game Room APIs

def apply_leave_penalty(user_id, room):
    """Marks a leaver for score-based proportional rating change at round end.
    The flat -16 penalty is replaced by the end-of-round proportional system,
    which uses the quitter's score at the time they left. This is fairer —
    a player who left with a high score gets a smaller negative change than
    one who left with no score. A small abandonment bounty is still added to
    the pool for remaining players as a signal that the quitter disrupted the round.
    """
    player = room.get_player(user_id)
    if not player or player.is_ai:
        return

    # 1. Broad Exemption: 24h Rooms (>= 2h time limit)
    if room.time_limit >= 7200:
        with open(RATING_AUDIT_PATH, 'a') as log:
            log.write(f"[{time.time()}] Leave-rating SKIPPED for {player.username} in {room.room_id}: 24h room\n")
        return

    # 2. Activity Check: Only apply if they actually PARTICIPATED in this round.
    # If the room is in INTERMISSION, the round is already over — no action needed.
    if getattr(room, 'state', '') == 'intermission':
        with open(RATING_AUDIT_PATH, 'a') as log:
            log.write(f"[{time.time()}] Leave-rating SKIPPED for {player.username} in {room.room_id}: Intermission\n")
        return

    # 2b. Mid-Round Exemption: Do not penalize if they joined mid-round.
    is_late_joiner = getattr(player, 'joined_mid_round', False)
    if is_late_joiner:
        with open(RATING_AUDIT_PATH, 'a') as log:
            log.write(f"[{time.time()}] Leave-rating SKIPPED for {player.username} in {room.room_id}: Joined mid-round\n")
        return

    has_score = (player.score > 0)
    has_words = (len(player.submitted_words) > 0)

    if not (has_score or has_words):
        with open(RATING_AUDIT_PATH, 'a') as log:
            log.write(f"[{time.time()}] Leave-rating SKIPPED for {player.username} in {room.room_id}: No activity (score={player.score}, words={len(player.submitted_words)})\n")
        return

    # 3. Check if others are still playing (Human starters only).
    other_participants = [
        p for p in room.players
        if str(p.user_id) != str(user_id)
        and not p.is_ai
        and not getattr(p, 'is_guest', False)
        and not getattr(p, 'joined_mid_round', False)
    ]

    if not other_participants:
        with open(RATING_AUDIT_PATH, 'a') as log:
            log.write(f"[{time.time()}] Leave-rating SKIPPED: No other registered human STARTERS in {room.room_id}.\n")
        return

    # 4. Log the leave event with the score at time of leaving.
    # The actual rating change will be computed proportionally at round end
    # via round_quitters (the player's score and rating at leave time remain in the pool).
    with open(RATING_AUDIT_PATH, 'a') as log:
        log.write(f"[{time.time()}] Leave-rating QUEUED for {player.username} in {room.room_id}: "
                  f"score={player.score}, rating={player.rating}, words={len(player.submitted_words)}. "
                  f"Proportional change will apply at round end via round_quitters.\n")


def cleanup_user_rooms(user_id, exclude_room_id=None):
    """Remove user from all rooms except exclude_room_id and 24h persistent rooms"""
    for rid in list(room_manager.rooms.keys()):
        if str(rid) == str(exclude_room_id):
            continue
        room = room_manager.rooms.get(rid)
        if not room:
            continue
        
        # PERSISTENCE RULE: Only 24h daily rooms persist across rooms
        if room.time_limit >= 7200:
            continue
            
        # Apply leave penalty if applicable
        apply_leave_penalty(user_id, room)

        # Remove from players (Force removal, clear from active players)
        room.remove_player(user_id, force=True)
        if not hasattr(room, 'left_users'):
            room.left_users = {}
        room.left_users[str(user_id)] = time.time()

def cleanup_user_rooms_entirely(user_id):
    """FORCED removal from ALL rooms (skipping 24h skip for explicit Logout) - used for Logout"""
    for rid in list(room_manager.rooms.keys()):
        room = room_manager.rooms.get(rid)
        if not room:
            continue
        
        # Apply leave penalty if applicable (non-24h only, typically)
        if room.time_limit < 7200:
            apply_leave_penalty(user_id, room)

        # Force removal from players (clears past_players too so they don't auto-restore)
        room.remove_player(user_id, force=True)

@app.route('/api/room/create', methods=['POST'])
def create_room():
    try:
        if 'user_id' not in session:
            return jsonify({'error': 'Not authenticated'}), 401
        
        # Timeout check
        is_to, _, rem_str, _, _, reason_val = check_user_timeout(session.get('user_id') or session.get('username'))
        if is_to:
            r_text = reason_val or 'Moderator timeout'
            return jsonify({
                'error': f'You are temporarily timed out for another {rem_str}.',
                'timed_out': True,
                'remaining': rem_str,
                'timeout_reason': r_text,
                'reason': f'timeout:{rem_str}|{r_text}'
            }), 403
        
        data = request.get_json() or {}
        game_type = data.get('game_type', 'standard')
        time_limit = int(data.get('time_limit') or 45)
        board_dimensions = str(data.get('board_dimensions') or '4x4')
        
        try:
            min_rating = int(data.get('min_rating') or 0)
        except (TypeError, ValueError):
            min_rating = 0
            
        try:
            max_rating = int(data.get('max_rating') or 9999)
        except (TypeError, ValueError):
            max_rating = 9999
        
        # Guest Restriction: Guests cannot create Split Points / FCFS rooms or rooms with rating limits
        if session.get('is_guest', False):
            if str(game_type).lower().replace('solo_', '') in ('fcfs', 'split', 'split_points'):
                return jsonify({'error': 'Guests are not allowed to play in First Come First Serve and Split Points rooms.'}), 403
            if min_rating > 0 or max_rating < 9999:
                return jsonify({'error': 'RANK_REJECT: Guest users are not allowed to create rooms with rating limits. Please register to unlock this feature.'}), 403
        
        # Get configuration-specific rating & stats in 1 single connection
        clean_game_type = str(game_type).lower().replace('solo_', '')
        clean_board_dims = str(board_dimensions).lower()
        clean_time_limit = int(time_limit)
        config_key = f"{clean_game_type}|{clean_board_dims}|{clean_time_limit}"
        rating = 1200
        games_played = 0
        country_flag = '🏳️'
        r_info = {'rating': 1200, 'is_unrated': False, 'provisional_games': 0, 'provisional_ratings_sum': 0.0, 'provisional_rating': 1200.0}
        
        if session.get('is_guest', False):
            rating = 0
        else:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            try:
                cur = conn.execute('SELECT games_played, country_flag FROM users WHERE id = ?', (session['user_id'],))
                u_row = cur.fetchone()
                if u_row:
                    games_played = u_row[0] if u_row[0] is not None else 0
                    if u_row[1]: country_flag = u_row[1]
                
                is_24h = (clean_time_limit >= 7200)
                r_info = get_user_config_rating_data(conn, session['user_id'], config_key, is_24h=is_24h)
                rating = r_info['rating']
            except Exception as e:
                print(f"[create_room] user stats query warning: {e}")
                rating = 1200
            finally:
                conn.close()

        has_limits = (min_rating > 0 or max_rating < 9999)
        if has_limits:
            if min_rating > max_rating:
                return jsonify({'error': f'Minimum rating ({min_rating}) cannot be greater than maximum rating ({max_rating}).'}), 400
            if rating < min_rating or rating > max_rating:
                max_str = str(max_rating) if max_rating < 9999 else "∞"
                range_str = f"{min_rating} - {max_str}"
                return jsonify({'error': f'Your rating ({rating}) does not fall within your specified range ({range_str}).<br><br>Your rating has to be in your specified range for the room creation to continue.'}), 400

        # Accumulative, Subanagrams, and 24h rooms are permanent singletons per dimension; custom FCFS/Split rooms get unique IDs
        if str(game_type).lower() in ['accumulative', 'subanagrams'] or int(time_limit) >= 7200:
            generated_id = f"pub_v2_{game_type}_{board_dimensions}_{time_limit}".replace(' ', '_').lower()
        else:
            generated_id = f"room_{game_type}_{board_dimensions}_{time_limit}_{uuid.uuid4().hex[:8]}".replace(' ', '_').lower()
        _tc0 = time.time()
        print(f"[app.py] Generated ID for room: {generated_id}")
            
        room = room_manager.create_room(generated_id, game_type, time_limit, board_dimensions, min_rating, max_rating, is_private=False)
        _tc1 = time.time()
        
        # Ensure user is not in any other room
        cleanup_user_rooms(session['user_id'], exclude_room_id=room.room_id)
        _tc2 = time.time()
        
        # Use the actual ID (could be existing one if singleton)
        room_id = room.room_id
        
        room.add_player(session['user_id'], session['username'], rating, 
                        games_played=games_played, country_flag=country_flag,
                        is_guest=session.get('is_guest', False),
                        is_unrated=r_info['is_unrated'],
                        provisional_games=r_info['provisional_games'],
                        provisional_ratings_sum=r_info['provisional_ratings_sum'],
                        provisional_rating=r_info['provisional_rating'],
                        config_games_played=r_info.get('config_games_played', 0))
        _tc3 = time.time()
        
        # Room creator is present from the inception of round 1 and never joined mid-round
        creator_player = room.get_player(session['user_id'])
        if creator_player:
            creator_player.joined_mid_round = False
        
        # Start first round immediately if room does not have a board
        if not room.board:
            print(f"[app.py] Kickstarting first round for NEW/EMPTY room {room_id}")
            if getattr(room, 'game_type', None) == 'subanagrams':
                # Subanagrams round generation takes < 5ms: execute synchronously so board is immediately ready!
                try:
                    room_manager.start_round(room_id)
                except Exception as e:
                    print(f"[app.py] Error in synchronous start_round for subanagrams room {room_id}: {e}")
            else:
                room.state = 'loading'
                room.starting_round = True
                room._round_start_init_time = time.time()
                if not getattr(room, '_start_round_thread_active', False):
                    room._start_round_thread_active = True
                    def _bg_start():
                        try:
                            room_manager.start_round(room_id)
                        except Exception as e:
                            print(f"[app.py] Error in background start_round for {room_id}: {e}")
                        finally:
                            room._start_round_thread_active = False
                    t = threading.Thread(target=_bg_start, daemon=True)
                    t.start()
        else:
            print(f"[app.py] Room {room_id} already has a board. Skipping redundant start_round.")

        # Return full state directly on creation so client renders instantly on 1 single roundtrip
        state = None
        try:
            state, _ = get_room_state_dict(room_id, uid=session.get('user_id'))
        except Exception as se:
            print(f"[create_room] warning getting state: {se}")
        _tc4 = time.time()
        print(f"[CreateTiming] uid={session.get('user_id')} room={room_id} total={_tc4-_tc0:.3f}s (rm={_tc1-_tc0:.3f}s clean={_tc2-_tc1:.3f}s add={_tc3-_tc2:.3f}s state={_tc4-_tc3:.3f}s)")

        return jsonify({'success': True, 'room_id': room_id, 'state': state})
    except Exception as e:
        import traceback
        print(f"[create_room] Error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': f'Room Creation Error: {str(e)}'}), 400

@app.route('/api/room/<room_id>/join', methods=['POST'])
def join_room(room_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    # Ban check
    client_ip = get_client_ip(request)
    u_lower = (session.get('username') or '').strip().lower()
    is_moderator = is_mod(session.get('username'))
    if not is_moderator:
        if (u_lower and u_lower in BANNED_USERNAMES_REASONS) or (client_ip and client_ip in BANNED_IPS_CACHE):
            ban_reason = (u_lower and BANNED_USERNAMES_REASONS.get(u_lower)) or BANNED_IPS_REASONS.get(client_ip) or "Permanent ban: Violation of community rules"
            return jsonify({'error': f'Your account / IP address has been permanently banned.\nReason: {ban_reason}', 'banned': True, 'is_banned': True}), 403

    # Verify account exists in database (detect deleted/banned users with stale session cookies)
    if not session.get('is_guest'):
        conn_v = sqlite3.connect(DB_PATH, timeout=5)
        user_exists = conn_v.execute("SELECT id FROM users WHERE id = ?", (session['user_id'],)).fetchone()
        conn_v.close()
        if not user_exists:
            session.clear()
            return jsonify({'error': 'Your account has been deleted or permanently banned.', 'banned': True, 'is_banned': True}), 403
    
    # Timeout check
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(session.get('user_id') or session.get('username'))
    if is_to:
        r_text = reason_val or 'Moderator timeout'
        return jsonify({
            'error': f'You are temporarily timed out for another {rem_str}.',
            'timed_out': True,
            'remaining': rem_str,
            'timeout_reason': r_text,
            'reason': f'timeout:{rem_str}|{r_text}'
        }), 403
    
    user_id = session['user_id']
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    
    # Get configuration-specific rating (Strip solo_ prefix to match game_room.py consolidation)
    game_type_base = room.game_type.replace('solo_', '')
    config_key = f"{game_type_base}|{room.board_dimensions}|{room.time_limit}"
    rating = 1200
    r_info = {'rating': 1200, 'is_unrated': False, 'provisional_games': 0, 'provisional_ratings_sum': 0.0, 'provisional_rating': 1200.0}
    
    if session.get('is_guest', False):
        rating = 0
    else:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        try:
            is_24h = (room.time_limit >= 7200)
            r_info = get_user_config_rating_data(conn, session['user_id'], config_key, is_24h=is_24h)
            rating = r_info['rating']
        except Exception as e:
            print(f"[join_room] rating fetch warning: {e}")
            rating = 1200
        finally:
            conn.close()
        
    # Check for spectator request
    data = request.get_json() or {}
    # Unlimited players for Accumulative/Solo/Subanagrams, and force player mode
    if room.game_type in ['accumulative', 'solo_accumulative', 'subanagrams'] or getattr(room, 'is_solo', False):
        room.max_players = 9999
        as_spectator = False
    else:
        as_spectator = data.get('as_spectator', False)

    # Guest Restriction: Guests cannot play in Split Points or First Come First Serve rooms (spectating allowed)
    if session.get('is_guest', False) and not as_spectator and game_type_base in ('fcfs', 'split', 'split_points'):
        return jsonify({'error': 'Guests are not allowed to play in First Come First Serve and Split Points rooms. You can watch users play by pressing "Closed Rooms" and then "Spectate", or play in ACCUMULATIVE or SUBANAGRAMS.'}), 403

    # Ensure user is not in any other room
    cleanup_user_rooms(session['user_id'], exclude_room_id=room_id)
    if hasattr(room, 'left_users') and str(user_id) in room.left_users:
        del room.left_users[str(user_id)]

    if as_spectator:
        room.add_spectator(user_id, session['username'], rating)
        room.update_player_activity(user_id)
        state = None
        try: state, _ = get_room_state_dict(room_id, uid=user_id)
        except Exception: pass
        return jsonify({'success': True, 'role': 'spectator', 'state': state})

    # Rating limit check for FCFS, SP, and rating-restricted rooms: force spectator mode if rating outside limits
    has_limits = (room.min_rating > 0 or room.max_rating < 9999)
    if has_limits and (rating < room.min_rating or rating > room.max_rating or session.get('is_guest', False)):
        room.add_spectator(user_id, session['username'], rating)
        room.update_player_activity(user_id)
        state = None
        try: state, _ = get_room_state_dict(room_id, uid=user_id)
        except Exception: pass
        return jsonify({'success': True, 'role': 'spectator', 'notice': 'Rating outside room limit; spectator mode activated.', 'state': state})

    # Get extra stats (games_played, country_flag)
    games_played = 0
    country_flag = '🏳️'
    has_exceptional = False # User request: Do not give trophy on join
    
    if not session.get('is_guest', False):
        conn = sqlite3.connect(DB_PATH, timeout=30)
        try:
             # Basic Stats
             cur = conn.execute('SELECT games_played, country_flag FROM users WHERE id = ?', (user_id,))
             row = cur.fetchone()
             if row:
                 games_played = row[0]
                 if row[1]: country_flag = row[1]
        except Exception as e:
            print(f"Error checking stats: {e}")
        finally:
            conn.close()
    
    # Try to join as player
    # Pass has_exceptional_round
    success = room.add_player(user_id, session['username'], rating, 
                             games_played=games_played, country_flag=country_flag, 
                             manual_accessed=False, is_guest=session.get('is_guest', False),
                             is_unrated=r_info['is_unrated'],
                             provisional_games=r_info['provisional_games'],
                             provisional_ratings_sum=r_info['provisional_ratings_sum'],
                             provisional_rating=r_info['provisional_rating'],
                             config_games_played=r_info.get('config_games_played', 0))
    if success:
        p = room.get_player(user_id) or room.players[-1]
        p.has_exceptional_round = has_exceptional 
        room.update_player_activity(user_id)
        state = None
        try: state, _ = get_room_state_dict(room_id, uid=user_id)
        except Exception: pass
        return jsonify({'success': True, 'role': 'player', 'max_players': room.max_players, 'joined_mid_round': getattr(p, 'joined_mid_round', False), 'state': state})
    else:
        # If room is full, automatically join as spectator instead of failing (except Accumulative and Subanagrams)
        if room.game_type in ['accumulative', 'solo_accumulative', 'subanagrams']:
             return jsonify({'error': "Could not join room. Please try again."}), 409
        
        print(f"[app.py] Room {room_id} is full. Automatically joining {session['username']} as spectator.")
        room.add_spectator(user_id, session['username'], rating)
        room.update_player_activity(user_id)
        state = None
        try: state, _ = get_room_state_dict(room_id, uid=user_id)
        except Exception: pass
        return jsonify({'success': True, 'role': 'spectator', 'state': state})

@app.route('/api/room/<room_id>/leave', methods=['POST', 'GET'])
def leave_room(room_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    room = room_manager.get_room(room_id)
    if room:
        # Apply leave penalty if applicable
        apply_leave_penalty(session['user_id'], room)
        
        room.remove_player(session['user_id'], force=True)
        if not hasattr(room, 'left_users'):
            room.left_users = {}
        room.left_users[str(session['user_id'])] = time.time()
        
        if hasattr(room, 'evicted_users') and str(session['user_id']) in room.evicted_users:
            del room.evicted_users[str(session['user_id'])]
        
        # USER REQUEST: Immediate cleanup if no humans left
        humans = [p for p in room.players if not p.is_ai]
        is_daily = (room.time_limit >= 7200)
        is_public = room_id.startswith('pub_')
        if len(humans) == 0 and not is_daily and not is_public:
            # Kick remaining spectators if any (Double-down on game_room.py logic)
            room.is_closing = True
            room.spectators = []
                 
            print(f"[app.py] Room {room_id} has no humans left. Deleting immediately.")
            room_manager.delete_room(room_id)
    
    return jsonify({'success': True})

@app.route('/api/room/<room_id>/stand-up', methods=['POST'])
def stand_up_room(room_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Not logged in'}), 401

    user_id = session['user_id']
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'success': False, 'error': 'Room not found'}), 404

    base_gt = str(getattr(room, 'game_type', '') or '').replace('solo_', '').lower()
    if base_gt not in ('fcfs', 'split', 'split_points', '3d') or getattr(room, 'is_solo', False) or getattr(room, 'time_limit', 0) >= 7200:
        return jsonify({'success': False, 'error': 'Stand Up is only available in FCFS, Split Points, and Cube rooms.'}), 400

    # If already spectating, return current state cleanly
    if room.get_spectator(user_id):
        return jsonify({'success': True, 'role': 'spectator', 'state': room.get_state(user_id)})

    # Require at least one other human player to remain in the room
    other_humans = [p for p in room.players if not getattr(p, 'is_ai', False) and str(p.user_id) != str(user_id)]
    if not other_humans:
        return jsonify({'success': False, 'error': 'Cannot stand up when you are the only player in the room.'}), 400

    player = room.get_player(user_id)
    rating = getattr(player, 'rating', 1200) if player else 1200
    if player:
        apply_leave_penalty(user_id, room)
        room.remove_player(user_id, force=True)

    uname = session.get('username') or (getattr(player, 'username', None) if player else None) or 'Player'
    added = room.add_spectator(user_id, uname, rating, announce=False)
    if not added and not room.get_spectator(user_id):
        return jsonify({'success': False, 'error': 'Unable to enter spectator mode.'}), 400

    room.add_chat_message("System", f"{uname} has stood up.", is_system=True)
    room_manager.update_presence(user_id)
    return jsonify({'success': True, 'role': 'spectator', 'state': room.get_state(user_id)})

@app.route('/api/room/<room_id>/instant-board', methods=['POST'])
def force_instant_board_route(room_id):
    if 'user_id' in session:
        room_manager.update_presence(session['user_id'])
    room = room_manager.force_instant_board(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    return jsonify({'success': True, 'state': room.state, 'round': room.current_round})

@app.route('/api/client-diag', methods=['POST'])
def client_diag():
    try:
        body = request.get_data(as_text=True)[:3000]
        print(f"[Client-Diag-Recv] t={time.time():.1f} uid={session.get('user_id')} ua={'mobile' if 'Mobi' in request.headers.get('User-Agent', '') else 'desktop'} {body}")
    except Exception:
        pass
    return ('', 204)

@app.route('/api/rooms', methods=['GET'])
def list_rooms():
    if 'user_id' in session:
        room_manager.update_presence(session['user_id'])
    game_type = request.args.get('game_type')
    board_dimensions = request.args.get('board_dimensions')
    time_limit_raw = request.args.get('time_limit')
    time_limit = None
    if time_limit_raw is not None:
        try:
            time_limit = int(time_limit_raw)
        except (ValueError, TypeError):
            pass
    
    active_rooms = []
    
    for room_id, room in list(room_manager.rooms.items()):
        try:
            # Exclude solo and private rooms from public listing
            if room.is_solo or getattr(room, 'is_private', False):
                continue
                
            matches_game = not game_type or str(room.game_type).lower() == str(game_type).lower()
            matches_board = not board_dimensions or str(room.board_dimensions).lower() == str(board_dimensions).lower()
            try:
                room_t = int(room.time_limit)
            except (ValueError, TypeError):
                room_t = 45
            matches_time = time_limit is None or room_t == time_limit
            
            if matches_game and matches_board and matches_time:
                humans = [p for p in room.players if not getattr(p, 'is_ai', False)]
                is_daily = (room_t >= 7200)
                # Only list rooms that have at least 1 active human player (or 24h daily rooms).
                # Empty rooms should never be visible in the lobby.
                if len(humans) == 0 and not is_daily:
                    continue
                
                # Calculate average rating safely (excluding Guests)
                p_count = len(room.players)
                non_guest_ratings = [
                    (getattr(p, 'rating', 1200) if getattr(p, 'rating', 1200) is not None else 1200)
                    for p in room.players
                    if not str(getattr(p, 'username', '') or '').startswith('Guest_')
                ]
                avg_rating = round(sum(non_guest_ratings) / len(non_guest_ratings)) if non_guest_ratings else 0
                
                players_list = []
                for p in room.players:
                    p_uname = getattr(p, 'username', 'Player') or 'Player'
                    p_rat = getattr(p, 'rating', 1200)
                    if p_rat is None: p_rat = 1200
                    p_uid = getattr(p, 'user_id', 0) or 0
                    players_list.append({'username': p_uname, 'rating': p_rat, 'user_id': p_uid})

                active_rooms.append({
                    'room_id': room.room_id,
                    'game_type': str(room.game_type),
                    'board_dimensions': str(room.board_dimensions),
                    'time_limit': room_t,
                    'player_count': p_count,
                    'max_players': room.max_players,
                    'min_rating': room.min_rating,
                    'max_rating': room.max_rating,
                    'average_rating': avg_rating,
                    'display_average_rating': avg_rating,
                    'state': room.state,
                    'current_round': room.current_round,
                    'players': players_list
                })
        except Exception as err:
            print(f"[list_rooms] Error formatting room {room_id}: {err}")
            
    user_id = session.get('user_id')
    client_ip = get_client_ip(request)
    u_lower = (session.get('username') or '').strip().lower()
    is_banned = bool((client_ip and client_ip in BANNED_IPS_CACHE) or (u_lower and u_lower in BANNED_USERNAMES_REASONS))
    ban_reason = (BANNED_USERNAMES_REASONS.get(u_lower) or BANNED_IPS_REASONS.get(client_ip) or "Violation of community rules") if is_banned else None

    is_to, _, rem_str, _, _, reason_val = check_user_timeout(user_id, client_ip=client_ip)
    if is_banned:
        is_to = True
        rem_str = 'Permanent Ban'
        reason_val = ban_reason
            
    return jsonify({
        'rooms': active_rooms,
        'timed_out': is_to,
        'banned': is_banned,
        'is_banned': is_banned,
        'ban_reason': ban_reason,
        'remaining': rem_str if is_to else None,
        'timeout_reason': reason_val if is_to else None
    })

@app.route('/api/lobby-stats', methods=['GET'])
def get_lobby_stats():
    """Get aggregated player counts for all game configurations"""
    stats = {}
    config_humans = {}  # key -> set(user_id)
    now = time.time()
    
    for room in list(room_manager.rooms.values()):
        try:
            # Hide private rooms and custom solo practice from lobby stats.
            # Public singleton hubs (pub_...) are never skipped as solo!
            is_pub = str(getattr(room, 'room_id', '')).startswith('pub_')
            if getattr(room, 'is_private', False):
                continue
            if not is_pub and (room.is_solo or 'practice_' in str(getattr(room, 'room_id', ''))):
                continue
                
            try:
                t_lim = int(room.time_limit)
            except (ValueError, TypeError):
                t_lim = 45
            is_daily = (t_lim >= 7200)
            
            # Aggregate all active players (and spectators, and daily archives for 24h rooms)
            all_candidate_players = list(room.players)
            candidate_uids = {str(getattr(p, 'user_id', None) or getattr(p, 'username', '')) for p in all_candidate_players}
            if hasattr(room, 'spectators') and room.spectators:
                for s in room.spectators:
                    s_uid = str(getattr(s, 'user_id', None) or getattr(s, 'username', ''))
                    if s and s_uid and s_uid not in candidate_uids:
                        all_candidate_players.append(s)
                        candidate_uids.add(s_uid)
            if is_daily and hasattr(room, 'past_players') and isinstance(room.past_players, dict):
                for pp in room.past_players.values():
                    pp_uid = str(getattr(pp, 'user_id', None) or getattr(pp, 'username', ''))
                    if pp and pp_uid and pp_uid not in candidate_uids:
                        all_candidate_players.append(pp)
                        candidate_uids.add(pp_uid)
            
            humans = []
            for p in all_candidate_players:
                if getattr(p, 'is_ai', False):
                    continue
                # For real-time rooms (non-24h), count players active within room inactivity window (600s) or freshly joined
                if not is_daily:
                    p_active = getattr(p, 'last_active', 0)
                    if p_active > 0 and (now - p_active) > 600:
                        continue
                humans.append(p)
                
            if len(humans) == 0 and not is_daily:
                continue
                
            # Create a unique key for this configuration (case-insensitive, strip solo_ prefix)
            clean_type = str(room.game_type).lower().replace('solo_', '')
            key = f"{clean_type}|{str(room.board_dimensions).lower()}|{t_lim}"
            
            if key not in config_humans:
                config_humans[key] = set()
            for h in humans:
                uid = str(getattr(h, 'user_id', None) or getattr(h, 'username', ''))
                if uid:
                    config_humans[key].add(uid)
        except Exception as err:
            print(f"[get_lobby_stats] Error processing room {getattr(room, 'room_id', 'unknown')}: {err}")
    
    for key, user_set in config_humans.items():
        stats[key] = len(user_set)
    
    user_id = session.get('user_id')
    client_ip = get_client_ip(request)
    u_lower = (session.get('username') or '').strip().lower()
    is_banned = bool((client_ip and client_ip in BANNED_IPS_CACHE) or (u_lower and u_lower in BANNED_USERNAMES_REASONS))
    ban_reason = (BANNED_USERNAMES_REASONS.get(u_lower) or BANNED_IPS_REASONS.get(client_ip) or "Violation of community rules") if is_banned else None

    is_to, _, rem_str, _, _, reason_val = check_user_timeout(user_id, client_ip=client_ip)
    if is_banned:
        is_to = True
        rem_str = 'Permanent Ban'
        reason_val = ban_reason
    
    return jsonify({
        'stats': stats,
        'timed_out': is_to,
        'banned': is_banned,
        'is_banned': is_banned,
        'ban_reason': ban_reason,
        'remaining': rem_str if is_to else None,
        'timeout_reason': reason_val if is_to else None
    })

@app.route('/api/lobby/leave', methods=['POST', 'GET'])
def leave_lobby():
    """Explicitly remove current user from active lobby presence."""
    if 'user_id' in session:
        user_id = session['user_id']
        lobby_manager.remove_user(user_id)
    if 'username' in session:
        lobby_manager.remove_user(session['username'])
    return jsonify({'success': True})

@app.route('/api/lobby/chat', methods=['GET'])
def get_lobby_chat():
    """Fetch active lobby players and the 100-message chat history."""
    is_prefetch = (request.headers.get('Purpose') == 'prefetch' or 
                   request.headers.get('Sec-Purpose') == 'prefetch')
    is_passive = (request.args.get('presence') == '0' or is_prefetch)
    
    if 'user_id' in session and not is_passive:
        user_id = session['user_id']
        username = session.get('username') or 'Guest'
        is_guest = session.get('is_guest', False)
        rating = 1200
        avatar_url = None
        country_flag = None
        
        if not is_guest:
            try:
                conn = sqlite3.connect(DB_PATH, timeout=30)
                cur = conn.execute('SELECT rating, avatar_url, country_flag FROM users WHERE id = ?', (user_id,))
                row = cur.fetchone()
                if row:
                    rating = row[0] if row[0] is not None else 1200
                    avatar_url = row[1]
                    country_flag = row[2]
                conn.close()
            except Exception as e:
                print(f"[get_lobby_chat] DB error: {e}")
        
        lobby_manager.update_presence(user_id, username, rating, avatar_url, country_flag=country_flag)

        # Failsafe: Remove user from any non-24h game room where their in-room polling has ceased (>15s)
        try:
            now_t = time.time()
            for r in list(room_manager.rooms.values()):
                if getattr(r, 'time_limit', 0) < 7200:
                    p_in_room = next((p for p in getattr(r, 'players', []) if str(p.user_id) == str(user_id)), None)
                    if p_in_room and (now_t - getattr(p_in_room, 'last_active', 0)) > 15:
                        print(f"[get_lobby_chat] Removing stale lobby player {username} (ID={user_id}) from room {r.room_id}")
                        apply_leave_penalty(user_id, r)
                        r.remove_player(user_id, force=True)
                    s_in_room = next((s for s in getattr(r, 'spectators', []) if str(s.user_id) == str(user_id)), None)
                    if s_in_room and (now_t - getattr(s_in_room, 'last_active', 0)) > 15:
                        r.remove_player(user_id, force=True)
        except Exception as stale_err:
            print(f"[get_lobby_chat] Stale room cleanup error: {stale_err}")
    
    state = lobby_manager.get_lobby_state()
    return jsonify(state)

@app.route('/api/lobby/chat', methods=['POST'])
def send_lobby_chat():
    """Send a message to Lobby Chat with 100-message FIFO buffer."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    user_id = session['user_id']
    username = session.get('username') or 'Guest'
    is_guest = session.get('is_guest', False)
    
    client_ip = get_client_ip(request)

    # Check user discipline / timeout
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(user_id or username, client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Moderator timeout'
        return jsonify({
            'error': f'You are temporarily timed out from chatting for another {rem_str}.\nReason: {r_text}',
            'timed_out': True,
            'remaining': rem_str,
            'reason': f'timeout:{rem_str}|{r_text}'
        }), 403
    
    data = request.get_json(silent=True) or {}
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'error': 'Message cannot be empty'}), 400
    
    message = message[:1000]

    # Flood & spam check
    is_blocked, spam_msg, is_penalty = check_flood_and_spam(user_id, client_ip, message, context='chat')
    if is_blocked:
        dur_msg = ""
        penalty = None
        if is_penalty:
            penalty = apply_automated_penalty(user_id, username, client_ip, reason=spam_msg)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({
                'error': f"{spam_msg}.{dur_msg}",
                'timed_out': True,
                'remaining': penalty['duration_str'] if penalty else None,
                'duration_str': penalty['duration_str'] if penalty else None,
                'timeout_until': penalty['timeout_until'] if penalty else None,
                'timeout_reason': spam_msg
            }), 400
        return jsonify({'error': spam_msg}), 400

    # AI Content Moderation
    mod_res = moderate_content(text=message)
    if mod_res.get("inappropriate"):
        reason = f"Inappropriate lobby chat: {mod_res.get('reason')}"
        penalty = apply_automated_penalty(user_id, username, client_ip, reason=reason)
        dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
        return jsonify({
            'error': f"Inappropriate content detected: {mod_res.get('reason')}.{dur_msg}",
            'timed_out': True,
            'remaining': penalty['duration_str'] if penalty else None,
            'duration_str': penalty['duration_str'] if penalty else None,
            'timeout_until': penalty['timeout_until'] if penalty else None,
            'timeout_reason': reason
        }), 400
    
    rating = 1200
    avatar_url = None
    country_flag = None
    if not is_guest:
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30)
            cur = conn.execute('SELECT rating, avatar_url, country_flag FROM users WHERE id = ?', (user_id,))
            row = cur.fetchone()
            if row:
                rating = row[0] if row[0] is not None else 1200
                avatar_url = row[1]
                country_flag = row[2]
            conn.close()
        except Exception as e:
            print(f"[send_lobby_chat] DB error: {e}")
    
    lobby_manager.update_presence(user_id, username, rating, avatar_url, country_flag=country_flag)
    lobby_manager.add_message(user_id, username, rating, message, country_flag=country_flag)
    
    state = lobby_manager.get_lobby_state()
    return jsonify({
        'success': True,
        'count': state['count'],
        'players': state['players'],
        'messages': state['messages']
    })

def _extract_board_letter_counts(board):
    """Return (fixed_counter, choice_pairs, allowed_chars) from a 1D/2D/3D board."""
    from collections import Counter
    fixed = Counter()
    choices = []
    allowed = set()
    if not board:
        return fixed, choices, allowed

    def _walk(node):
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif node is not None:
            t = str(node).strip().upper()
            if not t:
                return
            if '/' in t:
                opts = [p.strip() for p in t.split('/') if p.strip()]
                if opts:
                    choices.append(opts)
                    for o in opts:
                        for ch in o:
                            if ch.isalpha():
                                allowed.add(ch)
            else:
                for ch in t:
                    if ch.isalpha():
                        fixed[ch] += 1
                        allowed.add(ch)

    _walk(board)
    return fixed, choices, allowed


def _can_form_from_board(word, fixed, choices):
    """Return True if word can be formed from the multiset of letters on the board."""
    from collections import Counter
    wc = Counter(word)
    deficit = []
    for ch, cnt in wc.items():
        short = cnt - fixed.get(ch, 0)
        if short > 0:
            for _ in range(short):
                deficit.append(ch)
    if not deficit:
        return True
    if len(deficit) > len(choices):
        return False

    def _match(idx, rem_choices):
        if idx == len(deficit):
            return True
        needed = deficit[idx]
        for ci, opts in enumerate(rem_choices):
            if any(needed in o for o in opts):
                if _match(idx + 1, rem_choices[:ci] + rem_choices[ci + 1:]):
                    return True
        return False

    return _match(0, choices)


_UNSCRAMBLE_WORDS_CACHE = {}


def _get_unscramble_candidates(dict_base, use_aw):
    key = (dict_base, bool(use_aw))
    cached = _UNSCRAMBLE_WORDS_CACHE.get(key)
    if cached is not None:
        return cached
    valid_words = word_validator.load_dictionary(dict_base, use_added_words=use_aw)
    filtered = [(w, frozenset(w)) for w in valid_words if 6 <= len(w) <= 9]
    _UNSCRAMBLE_WORDS_CACHE[key] = filtered
    return filtered


def _get_or_build_intermission_unscramble(room):
    """Build or return the intermission Unscramble sequence for the completed round."""
    if not room or room.state != 'intermission' or getattr(room, 'time_limit', 0) >= 7200:
        return None
    cached = getattr(room, 'intermission_unscramble', None)
    if isinstance(cached, dict) and cached.get('round') == room.current_round:
        return cached

    lengths = [9, 8, 7, 6]

    board = getattr(room, 'previous_board', None) or getattr(room, 'board', None)
    fixed, choices, allowed = _extract_board_letter_counts(board)
    prev_all = {str(w).strip().upper() for w in (getattr(room, 'previous_all_words', None) or []) if w}

    d_name = str(getattr(room, 'previous_dictionary', None) or getattr(room, 'current_dictionary', 'NWL'))
    use_aw = bool(getattr(room, 'previous_use_added_words', False)) or ('+ AW' in d_name.upper()) or ('+AW' in d_name.upper())
    dict_base = 'CSW' if 'CSW' in d_name.upper() else 'NWL'

    by_len_sig = {L: {} for L in lengths}
    if allowed:
        for w, w_set in _get_unscramble_candidates(dict_base, use_aw):
            if w in prev_all:
                continue
            if not w_set.issubset(allowed):
                continue
            if _can_form_from_board(w, fixed, choices):
                sig = ''.join(sorted(w))
                by_len_sig[len(w)].setdefault(sig, []).append(w)

    slots = []
    for L in lengths:
        sigs = by_len_sig.get(L, {})
        if sigs:
            sig = random.choice(list(sigs.keys()))
            cands = sigs[sig]
            answer = random.choice(cands)
            letters = list(answer)
            scrambled = answer
            for _ in range(15):
                random.shuffle(letters)
                cand_str = ''.join(letters)
                if cand_str != answer:
                    scrambled = cand_str
                    break
            slots.append({
                'length': L,
                'scrambled': scrambled,
                'answer': answer,
                'accepted': {answer},
                'solvers': [],
                'solved_users': set(),
            })
        else:
            slots.append({
                'length': L,
                'scrambled': '',
                'answer': '',
                'accepted': set(),
                'solvers': [],
                'solved_users': set(),
            })

    data = {'round': room.current_round, 'slots': slots}
    room.intermission_unscramble = data
    return data


def _build_unscramble_payload(room, username):
    """Return client-safe Unscramble state for the current intermission moment."""
    if not room or room.state != 'intermission' or getattr(room, 'time_limit', 0) >= 7200:
        return None
    start_ts = getattr(room, 'intermission_start_time', 0) or time.time()
    elapsed = max(0.0, time.time() - start_ts)

    if elapsed < 8.0:
        cached = getattr(room, 'intermission_unscramble', None)
        if not (isinstance(cached, dict) and cached.get('round') == room.current_round):
            if getattr(room, '_unscramble_building_round', None) != room.current_round:
                room._unscramble_building_round = room.current_round
                threading.Thread(target=_get_or_build_intermission_unscramble, args=(room,), daemon=True).start()
        return {
            'round': room.current_round,
            'phase': 'waiting',
            'wait_remaining': round(max(0.0, 8.0 - elapsed), 2),
            'lengths': [9, 8, 7, 6],
            'solvers': [],
            'solved_by_me': False,
        }

    data = _get_or_build_intermission_unscramble(room)
    if not data:
        return None
    slots = data.get('slots', [])
    lengths = [s['length'] for s in slots]

    adj = elapsed - 8.0
    slot_idx = int(adj // 13.0)
    if slot_idx >= len(slots):
        return {
            'round': data['round'],
            'phase': 'done',
            'lengths': lengths,
            'solvers': [],
            'solved_by_me': False,
        }

    within = adj % 13.0
    phase = 'guessing' if within < 10.0 else 'reveal'
    slot = slots[slot_idx]
    u_key = username.strip().lower() if username else ''
    return {
        'round': data['round'],
        'phase': phase,
        'slot_index': slot_idx,
        'total_slots': len(slots),
        'target_length': slot['length'],
        'lengths': lengths,
        'scrambled': slot['scrambled'],
        'answer': slot['answer'] if phase == 'reveal' else None,
        'answer_lists': get_word_dictionaries(slot['answer']) if (phase == 'reveal' and slot.get('answer')) else [],
        'phase_remaining': round(max(0.0, (10.0 - within) if phase == 'guessing' else (13.0 - within)), 2),
        'solvers': list(slot['solvers']),
        'solved_by_me': bool(u_key and u_key in slot['solved_users']),
    }


_USER_EXISTS_CACHE = {}

def get_room_state_dict(room_id, uid=None, is_bg_poll=False):
    import threading
    in_req = has_request_context()
    if uid is None and in_req:
        uid = session.get('user_id')
    user_rating_for_snapshot = None
    if in_req and not is_bg_poll:
        try:
            is_bg_poll = (request.args.get('bg') == '1')
        except Exception:
            is_bg_poll = False
    if uid:
        room_manager.update_presence(uid)
    
    room = room_manager.get_room(room_id)
    if room:
        if uid:
            # Eviction check (e.g. Moderator Ban or Inactivity)
            u_lower = (session.get('username') or '').strip().lower() if in_req else ''
            evicted_reason = getattr(room, 'evicted_users', {}).get(str(uid)) or getattr(room, 'evicted_users', {}).get(u_lower)
            if evicted_reason:
                room.remove_player(uid, force=True)
                print(f"[get_room_state] User {uid} detected in room.evicted_users! Returning 403 eviction response (Reason: {evicted_reason}).")
                return None, (jsonify({'error': f'You have been evicted: {evicted_reason}', 'evicted': True, 'banned': 'Banned' in evicted_reason, 'is_banned': 'Banned' in evicted_reason, 'reason': evicted_reason}), 403)

            # Ban check during room state polling
            client_ip = get_client_ip(request) if in_req else None
            is_moderator = is_mod(session.get('username')) if in_req else False
            if not is_moderator:
                if (u_lower and u_lower in BANNED_USERNAMES_REASONS) or (client_ip and client_ip in BANNED_IPS_CACHE):
                    room.remove_player(uid, force=True)
                    ban_reason = (u_lower and BANNED_USERNAMES_REASONS.get(u_lower)) or BANNED_IPS_REASONS.get(client_ip) or "Permanent ban: Violation of community rules"
                    return None, (jsonify({
                        'error': f'Your account / IP address has been permanently banned.\nReason: {ban_reason}',
                        'banned': True,
                        'is_banned': True,
                        'evicted': True,
                        'ban_reason': ban_reason
                    }), 403)

            # Verify registered user account still exists in database (cached 60s to avoid per-poll SQLite opens)
            if in_req and not session.get('is_guest'):
                now_ux = time.time()
                cached_ux = _USER_EXISTS_CACHE.get(uid)
                if cached_ux and (now_ux - cached_ux) < 60.0:
                    user_exists = True
                else:
                    conn_v = sqlite3.connect(DB_PATH, timeout=5)
                    user_exists = bool(conn_v.execute("SELECT id FROM users WHERE id = ?", (uid,)).fetchone())
                    conn_v.close()
                    if user_exists:
                        if len(_USER_EXISTS_CACHE) > 5000:
                            _USER_EXISTS_CACHE.clear()
                        _USER_EXISTS_CACHE[uid] = now_ux
                if not user_exists:
                    _USER_EXISTS_CACHE.pop(uid, None)
                    room.remove_player(uid, force=True)
                    session.clear()
                    return None, (jsonify({'error': 'Your account has been deleted or permanently banned.', 'banned': True, 'is_banned': True, 'evicted': True}), 403)
            
            # Timeout check during room state polling
            is_to, _, rem_str, _, _, reason_val = check_user_timeout(uid)
            if is_to:
                room.remove_player(uid)
                r_text = reason_val or 'Moderator timeout'
                return None, (jsonify({
                    'error': f'You are currently timed out for another {rem_str}.',
                    'evicted': True,
                    'timed_out': True,
                    'remaining': rem_str,
                    'timeout_reason': r_text,
                    'reason': f'timeout:{rem_str}|{r_text}'
                }), 403)
            
            is_guest = session.get('is_guest', False) if in_req else False

            # Automatically sync active polling user into room.players OR room.spectators if not already present,
            # UNLESS the user has explicitly left this room!
            user_has_left = str(uid) in getattr(room, 'left_users', {})
            if not room.is_solo and not room.get_player(uid) and not room.get_spectator(uid) and not user_has_left:
                # Fetch user's rating for this room's configuration ONLY when first syncing
                rating = 1200
                games_played = 0
                country_flag = '🏳️'
                r_info = {'rating': 1200, 'is_unrated': False, 'provisional_games': 0, 'provisional_ratings_sum': 0.0, 'provisional_rating': 1200.0}
                if is_guest:
                    rating = 0
                else:
                    conn = sqlite3.connect(DB_PATH, timeout=10)
                    try:
                        game_type_base = str(room.game_type).replace('solo_', '')
                        config_key = f"{game_type_base}|{room.board_dimensions}|{room.time_limit}"
                        is_24h = (room.time_limit >= 7200)
                        r_info = get_user_config_rating_data(conn, uid, config_key, is_24h=is_24h)
                        rating = r_info['rating']
                        cur = conn.execute('SELECT games_played, country_flag FROM users WHERE id = ?', (uid,))
                        row2 = cur.fetchone()
                        if row2:
                            games_played = row2[0]
                            if row2[1]: country_flag = row2[1]
                    except Exception as e:
                        print(f"[get_room_state] Error fetching rating: {e}")
                    finally:
                        conn.close()

                has_limits = (room.min_rating > 0 or room.max_rating < 9999)
                is_out_of_range = has_limits and (rating < room.min_rating or rating > room.max_rating or is_guest)
                p_count = len([p for p in room.players if not p.is_ai])
                is_full = (p_count >= getattr(room, 'max_players', 8)) and (room.game_type not in ['accumulative', 'solo_accumulative'])

                if is_out_of_range or is_full:
                    print(f"[get_room_state] Auto-syncing user {session.get('username') if in_req else 'Player'} as SPECTATOR (rating: {rating}, limits: {room.min_rating}-{room.max_rating}, full: {is_full})")
                    room.add_spectator(uid, session.get('username', 'Player') if in_req else 'Player', rating)
                else:
                    room.add_player(uid, session.get('username', 'Player') if in_req else 'Player', rating, 
                                    games_played=games_played, country_flag=country_flag, 
                                    is_guest=is_guest,
                                    is_unrated=r_info['is_unrated'],
                                    provisional_games=r_info['provisional_games'],
                                    provisional_ratings_sum=r_info['provisional_ratings_sum'],
                                    provisional_rating=r_info['provisional_rating'],
                                    config_games_played=r_info.get('config_games_played', 0))

            p_obj = room.get_player(uid)
            if p_obj:
                user_rating_for_snapshot = 'Unrated' if getattr(p_obj, 'is_unrated', False) else getattr(p_obj, 'rating', 1200)
            else:
                s_obj = room.get_spectator(uid)
                user_rating_for_snapshot = getattr(s_obj, 'rating', 1200) if s_obj else 1200
            if p_obj:
                p_obj.game_room_chat = get_user_chat_setting(uid)
                p_obj._last_seen_before_update = getattr(p_obj, 'last_active', time.time())
                _gap = time.time() - p_obj._last_seen_before_update
                if _gap >= 15.0:
                    wake_arg_val = request.args.get('wake_up') if in_req else None
                    bg_arg_val = request.args.get('bg') if in_req else None
                    ua_val = ('mobile' if (in_req and 'Mobi' in request.headers.get('User-Agent', '')) else 'desktop')
                    print(f"[Gap-Diag] t={time.time():.1f} uid={uid} room={room_id} gap={_gap:.1f}s wake_up={wake_arg_val} bg={bg_arg_val} state={room.state} ua={ua_val}")
            idle_arg = request.args.get('idle') if in_req else None
            if p_obj and idle_arg is not None:
                try:
                    idle_val = max(0.0, float(idle_arg))
                    p_obj.user_last_interacted = time.time() - idle_val
                except (ValueError, TypeError):
                    pass

            if not is_bg_poll:
                room.update_player_activity(uid)

        # On-demand room participant inactivity check (10-minute threshold)
        if getattr(room, 'time_limit', 0) < 7200:
            room.check_inactivity(timeout=600, spec_timeout=600)

        if uid:
            if str(uid) in getattr(room, 'evicted_users', {}):
                reason = room.evicted_users.get(str(uid), 'inactivity')
                print(f"[get_room_state] User {uid} detected in room.evicted_users after check_inactivity! Returning 403 eviction response (Reason: {reason}).")
                return None, (jsonify({'error': f'You have been evicted: {reason}', 'evicted': True, 'reason': reason}), 403)

        # 1. On-demand state updates & next round transitions safeguard
        # If room is paused in 'waiting' and a human player/spectator is present/polling, wake up immediately!
        if in_req and request.args.get('wake_up') == '1':
            _wp = room.get_player(uid) if uid else None
            ua_val = ('mobile' if (in_req and 'Mobi' in request.headers.get('User-Agent', '')) else 'desktop')
            print(f"[WakeUp-Diag] uid={uid} room={room_id} state={room.state} tr={room.time_remaining:.1f} idle={(time.time() - getattr(_wp, '_last_seen_before_update', time.time())) if _wp else -1:.1f}s starting={getattr(room, 'starting_round', False)} ua={ua_val}")
        if is_bg_poll:
            pass  # Minimized-tab poll: never wake paused rooms or fast-forward rounds on its behalf
        elif room.state == 'waiting' and room.time_limit < 7200:
            humans = [p for p in room.players + room.spectators if not getattr(p, 'is_ai', False)]
            if len(humans) > 0:
                with room._state_lock:
                    is_stale_wait = getattr(room, 'starting_round', False) and (time.time() - getattr(room, '_round_start_init_time', 0) > 45.0)
                    if is_stale_wait:
                        room.starting_round = False
                        room._start_round_thread_launched = False
                    if not getattr(room, 'starting_round', False) and not getattr(room, '_start_round_thread_launched', False):
                        room._start_round_thread_launched = True
                        print(f"[get_room_state] Waking up paused room {room_id} asynchronously via start_next_round.")
                        threading.Thread(target=room_manager.start_next_round, args=(room_id,), daemon=True).start()
        elif room.state == 'intermission' and room.time_limit < 7200:
            now_t = time.time()
            # NEVER fast-forward intermission while time remains (in both Solo and Multiplayer rooms)!
            # Returning players sync cleanly to the current intermission countdown.
            if room.time_remaining <= 0:
                is_stale_start = getattr(room, 'starting_round', False) and (now_t - getattr(room, '_round_start_init_time', 0) > 12.0)
                with room._state_lock:
                    if is_stale_start:
                        room.starting_round = False
                        room._start_round_thread_launched = False
                    if not getattr(room, 'starting_round', False) and not getattr(room, '_start_round_thread_launched', False):
                        room._start_round_thread_launched = True
                        threading.Thread(target=room_manager.start_next_round, args=(room.room_id,), daemon=True).start()
            else:
                room.check_and_update_state()
        elif room.state == 'active' and room.time_limit < 7200:
            # NEVER replace or skip intermission when an active round expires.
            # Let check_and_update_state() transition to intermission naturally when round expires.
            room.check_and_update_state()
        else:
            room.check_and_update_state()
        room_manager.check_6x8_rescue(room)

        # Safeguard: if room is active but has no board/letters, or stuck in loading, force instant board immediately!
        has_letters = bool(room.board and len(room.board) > 0 and any(any(c and str(c).strip() for c in row) for row in room.board))
        is_stuck_loading = (room.state == 'loading') and (time.time() - getattr(room, '_round_start_init_time', 0) > 45.0)
        if (room.state == 'active' and not has_letters and not getattr(room, 'starting_round', False)) or is_stuck_loading:
            print(f"[get_room_state] Room {room_id} is {room.state} but has empty board / stuck. Force-loading instant board now...")
            room_manager.force_instant_board(room_id)

        # Safeguard: if room is intermission and time is up, trigger next round asynchronously (never block HTTP thread)
        if room.state == 'intermission' and room.time_remaining <= 0:
            is_stale_start = getattr(room, 'starting_round', False) and (time.time() - getattr(room, '_round_start_init_time', 0) > 12.0)
            if is_stale_start:
                with room._state_lock:
                    room.starting_round = False
                    room._start_round_thread_launched = False
                    if room.state == 'intermission' and not getattr(room, '_force_instant_launched', False):
                        room._force_instant_launched = True
                        print(f"[get_room_state] TR=0 for {room_id} with STALE starting_round (>12s). Launching force_instant_board asynchronously.")
                        threading.Thread(target=room_manager.force_instant_board, args=(room_id,), daemon=True).start()
            else:
                with room._state_lock:
                    if not getattr(room, 'starting_round', False) and not getattr(room, '_start_round_thread_launched', False):
                        room._start_round_thread_launched = True
                        print(f"[get_room_state] TR=0 for {room_id} — launching start_next_round asynchronously")
                        threading.Thread(target=room_manager.start_next_round, args=(room.room_id,), daemon=True).start()

        # 2. On-demand database backfill for previous day's board/history
        if room.time_limit >= 7200:
            room_manager.load_previous_day_data(room)
            if not getattr(room, 'daily_score_sums', None):
                room_manager.load_daily_score_sums(room)

    try:
        if not room:
            # User Request: STABILITY. Public hubs (pub_...) should be recreated on demand if they vanish (e.g. server restart)
            if room_id.startswith('pub_'):
                try:
                    parts = room_id.split('_')
                    if parts[1] == 'v2' and len(parts) >= 5:
                        g_type = parts[2]
                        dims = parts[3]
                        t_limit = int(parts[4])
                    elif len(parts) >= 4:
                        g_type = parts[1]
                        dims = parts[2]
                        t_limit = int(parts[3])
                    else:
                        raise ValueError("Invalid public room ID structure")
                        
                    print(f"[app.py] Reconstructing public singleton hub: {room_id} | Game: {g_type}, Dims: {dims}, Time: {t_limit}")
                    # Re-create room (create_room method handles singleton logic already)
                    room = room_manager.create_room(room_id, g_type, t_limit, dims, 0, 9999)
                    if room:
                        is_24h = (room.time_limit >= 7200)
                        if not is_24h:
                            # Start in intermission so the user has a graceful transition and doesn't jump midround!
                            with room._state_lock:
                                room.intermission_start_time = time.time()
                                room.spinner_params_generated = False
                                if hasattr(room, '_transition_spinner_launched'): delattr(room, '_transition_spinner_launched')
                                if hasattr(room, 'spinner_params_revealed'): delattr(room, 'spinner_params_revealed')
                                if hasattr(room, 'board_search_started'): delattr(room, 'board_search_started')
                                if hasattr(room, 'board_search_loading'): delattr(room, 'board_search_loading')
                                if hasattr(room, 'starting_round'): delattr(room, 'starting_round')
                                
                                # Instant Pre-Population: Ensure next_round_board is ready immediately (<1ms)
                                if room.game_type == 'subanagrams':
                                    from subanagrams_generator import generate_subanagrams_board_and_words
                                    from spinner_set import SpinnerSet
                                    sp = SpinnerSet.generate_subanagrams_params()
                                    res = generate_subanagrams_board_and_words(sp)
                                    if res:
                                        nb, nw, nbw, nparams = res
                                        room.next_round_board = nb
                                        room.next_round_words = nw
                                        room.next_round_bonus_cell = None
                                        room.next_round_bonus = nbw
                                        seq_len_actual = len(nb[0]) if (nb and len(nb) > 0 and isinstance(nb[0], list)) else len(nb)
                                        has_full = any(len(w) == seq_len_actual for w in nw)
                                        final_fmt = 'Word Guaranteed' if (has_full and nparams.get('mode') == 'word') else 'Totally Random'
                                        nparams['board_format'] = final_fmt
                                        nparams['mode'] = 'word' if final_fmt == 'Word Guaranteed' else 'random'
                                        room.next_round_format = final_fmt
                                        room.next_round_word_paths = {w: [] for w in nw}
                                        room.next_round_uniqueness = 0.0
                                        room.next_round_spinner_params = nparams
                                        room.next_spinner_params = nparams
                                        room.spinner_params_generated = True
                                        room.solving_complete = True
                                    else:
                                        room.next_round_board = None
                                        room.next_round_words = None
                                        room.next_round_word_paths = None
                                        room.next_round_bonus = None
                                        room.next_round_format = None
                                else:
                                    from board_generator import pop_any_cached_board, pop_compatible_cached_board
                                    from game_room import get_emergency_fallback_board
                                    sp_nxt = getattr(room, 'next_spinner_params', None) or getattr(room, 'spinner_params', None) or {}
                                    nd_dict = sp_nxt.get('dictionary', 'NWL')
                                    nd_aw = sp_nxt.get('use_added_words', False) or ('+ AW' in str(nd_dict).upper())
                                    nd_fmt = sp_nxt.get('board_format', 'Normal')
                                    nd_min = sp_nxt.get('min_word_length', 3)
                                    nd_wc = sp_nxt.get('word_count_range', '300-400' if nd_aw else '100-200')
                                    nd_diff = sp_nxt.get('difficulty', 'Medium')
                                    if getattr(room, 'is_solo', False) and getattr(room, 'initial_solo_params', None):
                                        if room.initial_solo_params.get('difficulty') and str(room.initial_solo_params.get('difficulty')).lower() != 'random':
                                            nd_diff = room.initial_solo_params['difficulty']
                                        if room.initial_solo_params.get('board_format') and str(room.initial_solo_params.get('board_format')).lower() != 'random':
                                            nd_fmt = SpinnerSet.resolve_specific_format(room.initial_solo_params['board_format'], nd_fmt)
                                        if room.initial_solo_params.get('min_word_length') and str(room.initial_solo_params.get('min_word_length')).lower() != 'random':
                                            nd_min = room.initial_solo_params['min_word_length']
                                        if room.initial_solo_params.get('dictionary') and str(room.initial_solo_params.get('dictionary')).lower() != 'random':
                                            nd_dict = room.initial_solo_params['dictionary']
                                        if 'use_added_words' in room.initial_solo_params:
                                            nd_aw = room.initial_solo_params['use_added_words']
                                        if room.initial_solo_params.get('word_count_range') and str(room.initial_solo_params.get('word_count_range')).lower() != 'random':
                                            nd_wc = room.initial_solo_params['word_count_range']

                                    pre_next = pop_compatible_cached_board(room.board_dimensions, nd_dict, nd_fmt, nd_min, nd_aw, word_count_range=nd_wc, difficulty=nd_diff)
                                    if not pre_next and nd_fmt == 'Normal':
                                        pre_next = pop_any_cached_board(room.board_dimensions, min_word_length=nd_min, target_format='Normal', dictionary=nd_dict, use_added_words=nd_aw, word_count_range=nd_wc, difficulty=nd_diff)
                                    if not pre_next:
                                        pre_next = get_emergency_fallback_board(room.board_dimensions, nd_fmt, room.time_limit, dictionary=nd_dict, use_added_words=nd_aw, target_range=nd_wc, min_word_length=nd_min, difficulty=nd_diff)
                                    if pre_next:
                                        if len(pre_next) >= 9:
                                            nb, nw, nc, nf, np, nr, nbw, _, nparams = pre_next
                                        else:
                                            nb, nw, nc, nf, np, nr, nbw, nparams = pre_next
                                        room.next_round_board = nb
                                        room.next_round_words = nw
                                        room.next_round_bonus_cell = nc
                                        room.next_round_bonus = nbw
                                        room.next_round_format = nf or 'Normal'
                                        room.next_round_word_paths = np or {}
                                        room.next_round_uniqueness = nr
                                        room.next_round_spinner_params = nparams or {}
                                        if getattr(room, 'is_solo', False) and getattr(room, 'initial_solo_params', None):
                                            if room.initial_solo_params.get('difficulty') and str(room.initial_solo_params.get('difficulty')).lower() != 'random':
                                                room.next_round_spinner_params['difficulty'] = room.initial_solo_params['difficulty']
                                            if room.initial_solo_params.get('board_format') and str(room.initial_solo_params.get('board_format')).lower() != 'random':
                                                room.next_round_spinner_params['board_format'] = SpinnerSet.resolve_specific_format(room.initial_solo_params['board_format'], room.next_round_spinner_params.get('board_format'))
                                                room.next_round_format = room.next_round_spinner_params['board_format']
                                        room.solving_complete = True
                                    else:
                                        room.next_round_board = None
                                        room.next_round_words = None
                                        room.next_round_word_paths = None
                                        room.next_round_bonus = None
                                        room.next_round_format = None
                                room.next_round_word_scores = None
                                room.next_round_total_words_count = len(room.next_round_words) if room.next_round_words else 0
                                room.next_round_counts_by_len = {}
                                room.next_round_total_points = 0
                                room.next_round_cell_density = None
                                room.next_round_initial_cell_density = None
                                room.next_spinner_params = None
                                room.next_round_difficulty = None
                                room.next_round_uniqueness = None

                            # Kickstart the spinner parameters and board search immediately in a background thread
                            # so the server starts generating the board while the user's frontend is loading.
                            def kickstart_first_board():
                                try:
                                    print(f"[app.py] Kickstarting background board pre-generation for reconstructed room {room_id}")
                                    room_manager.generate_spinner_params(room_id, reveal=False)
                                    room_manager.generate_spinner_params(room_id, reveal=True)
                                    room_manager.start_board_search(room_id)
                                except Exception as ex:
                                    print(f"[app.py] Error kickstarting first board on reconstruction: {ex}")
                            
                            import threading
                            threading.Thread(target=kickstart_first_board, daemon=True).start()
                        
                        # Re-add the active polling user as player right away
                        if 'user_id' in session:
                            user_id = session['user_id']
                            rating = 1200
                            games_played = 0
                            country_flag = '🏳️'
                            is_guest = session.get('is_guest', False)
                            
                            if not is_guest:
                                conn = sqlite3.connect(DB_PATH, timeout=30)
                                try:
                                    game_type_base = room.game_type.replace('solo_', '')
                                    config_key = f"{game_type_base}|{room.board_dimensions}|{room.time_limit}"
                                    # 24-hour rooms exception: load global rating from users table
                                    is_24h = (room.time_limit >= 7200)
                                    if is_24h:
                                        cursor = conn.execute('SELECT rating FROM users WHERE id = ?', (user_id,))
                                        row = cursor.fetchone()
                                        if row:
                                            rating = row[0]
                                        else:
                                            rating = 1200
                                    else:
                                        cursor = conn.execute('SELECT rating FROM user_ratings WHERE user_id = ? AND config_key = ?', 
                                                            (user_id, config_key))
                                        row = cursor.fetchone()
                                        if row:
                                            rating = row[0]
                                        else:
                                            # Every room starts the user at 1200, completely unique to this room configuration
                                            rating = 1200
                                    
                                    cur = conn.execute('SELECT games_played, country_flag FROM users WHERE id = ?', (user_id,))
                                    row2 = cur.fetchone()
                                    if row2:
                                        games_played = row2[0]
                                        if row2[1]:
                                            country_flag = row2[1]
                                except Exception as e:
                                    print(f"Error fetching stats on reconstruction: {e}")
                                finally:
                                    conn.close()
                            
                            room.add_player(user_id, session['username'], rating, 
                                            games_played=games_played, country_flag=country_flag, 
                                            manual_accessed=False, is_guest=is_guest)
                            room.update_player_activity(user_id)
                            
                            # Kickstart 24h room round if it has no board (e.g. first join of the day / server restart)
                            if is_24h and not room.board:
                                print(f"[app.py] Kickstarting first round for reconstructed 24h room {room_id}")
                                room.starting_round = True
                                room._round_start_init_time = time.time()
                                import threading
                                thread = threading.Thread(target=room_manager.start_round, args=(room_id,), daemon=True)
                                thread.start()
                except Exception as re_err:
                    print(f"[app.py] Could not reconstruct public hub {room_id}: {re_err}")

        if not room:
             return None, (jsonify({'error': 'Room not found (expired due to inactivity)'}), 404)
            
        user_id = uid or (session.get('user_id') if in_req else None)
        if user_id and not is_bg_poll:
            room.is_closing = False

        # USER REQUEST: Ensure the server transitions EXACTLY when the client hits 0:00.
        _hb_t0 = time.time()
        room.check_and_update_state()
        _hb_t1 = time.time()
        room_manager.check_6x8_rescue(room)
        _hb_t2 = time.time()

        # LAZY LOAD YESTERDAY'S HISTORY FOR 24H ROOMS (outside lock - may do DB I/O):
        if room.time_limit >= 7200 and (not getattr(room, 'previous_day_history', None) or len(room.previous_day_history) == 0):
            try:
                room_manager.get_yesterdays_history(room, room.current_round)
            except Exception as e:
                print(f"[app.py] Error lazy-loading yesterday's history for room {room_id}: {e}")

        # MILESTONE PROCESSING (asynchronous in background thread so HTTP response returns instantly in <10ms!).
        milestone = room.get_next_round_milestone()
        _hb_t3 = time.time()
        if milestone == 'spinner':
            if not getattr(room, '_transition_spinner_launched', False):
                room._transition_spinner_launched = True
                import threading
                threading.Thread(target=room_manager.generate_spinner_params, args=(room_id, False), daemon=True).start()
        elif milestone == 'easy_fallback':
            with room._state_lock:
                if not getattr(room, 'easy_fallback_applied', False):
                    room.easy_fallback_applied = True
                    import threading
                    threading.Thread(target=room_manager.apply_easy_fallback_and_search, args=(room_id,), daemon=True).start()
        elif milestone == 'reveal':
            if not getattr(room, 'spinner_params_revealed', False):
                import threading
                threading.Thread(target=room_manager.generate_spinner_params, args=(room_id, True), daemon=True).start()
        elif milestone == 'search':
            with room._state_lock:
                if not getattr(room, 'board_search_started', False) and not getattr(room, 'board_search_loading', False):
                    room.board_search_loading = True
                    import threading
                    threading.Thread(target=room_manager.start_board_search, args=(room_id,), daemon=True).start()
        elif milestone == 'start':
            with room._state_lock:
                if not getattr(room, 'starting_round', False) and not getattr(room, '_start_round_thread_launched', False):
                    room._start_round_thread_launched = True
                    import threading
                    threading.Thread(target=room_manager.start_next_round, args=(room_id,), daemon=True).start()
        _hb_t4 = time.time()

        ms_caus = (_hb_t1 - _hb_t0) * 1000
        ms_rescue = (_hb_t2 - _hb_t1) * 1000
        ms_milestone = (_hb_t4 - _hb_t3) * 1000
        if ms_caus > 50 or ms_rescue > 50 or ms_milestone > 50:
            print(f"[HB-TIMING] SLOW room={room_id} state={room.state} milestone={milestone} | caus={ms_caus:.0f}ms rescue={ms_rescue:.0f}ms milestone={ms_milestone:.0f}ms")

        # STATE SNAPSHOT (inside lock — fast attribute reads only, no I/O):
        with room._state_lock:
            is_revealed = room.spinner_params_revealed
            is_active = room.state == 'active'
            is_intermission = room.state == 'intermission'
            is_fcfs = (room.game_type == 'fcfs')
            
            # GLOBAL FOUND WORDS (Critical for FCFS accuracy)
            global_found = list(room.global_round_found_words) if hasattr(room, 'global_round_found_words') else []
            
            # FAIL-SAFE: If active but counts are missing, from a previous round, or out of sync with all_words, force a synchronous sync
            counts_obj = getattr(room, 'total_counts_by_len', {})
            counts_sum = sum(v for k, v in counts_obj.items() if str(k).isdigit()) if isinstance(counts_obj, dict) else 0
            min_l_val = 3 if getattr(room, 'game_type', '') == 'subanagrams' else int(getattr(room, 'current_min_length', 3) or 3)
            min_l_key = str(min_l_val)
            if is_active and getattr(room, 'all_words', None) and getattr(room, 'game_type', '') != 'subanagrams':
                actual_shortest = min(len(w) for w in room.all_words)
                if actual_shortest != min_l_val:
                    room.current_min_length = actual_shortest
                    min_l_val = actual_shortest
                    min_l_key = str(actual_shortest)
                    if isinstance(getattr(room, 'spinner_params', None), dict):
                        room.spinner_params['min_word_length'] = actual_shortest
                    if isinstance(getattr(room, 'frozen_revealed_params', None), dict):
                        room.frozen_revealed_params['min_word_length'] = actual_shortest
            needs_update = (
                not counts_obj
                or len(counts_obj) == 0
                or counts_obj.get('_round') != room.current_round
                or counts_sum != len(room.all_words or [])
                or counts_obj.get('_min_len', min_l_val) != min_l_val
                or (len(room.all_words or []) > 0 and getattr(room, 'game_type', '') != 'subanagrams' and counts_obj.get(min_l_key, 0) == 0)
            )
            
            if is_active and needs_update:
                print(f"[Remaining-Hardener] Found stale/missing counts (Round {counts_obj.get('_round') if counts_obj else 'None'} vs {room.current_round}, sum={counts_sum} vs {len(room.all_words or [])}) for {room_id}. Forcing sync.")
                room.update_counts_by_len()
                room.recalculate_total_points()

            # TOTAL POINTS HARDENER: If active and total_points_count is 0 or scores mismatch active words, compute it now inline
            scores_map = getattr(room, 'solved_words_with_scores', None)
            if is_active and (room.total_points_count == 0 or not isinstance(scores_map, dict) or len(scores_map) != len(room.all_words or [])):
                computed_pts = room.recalculate_total_points()
                if computed_pts == 0 and getattr(room, 'all_words', None):
                    # Ultra fallback: length-based estimate
                    fmt = str(getattr(room, 'current_board_format', '')).lower()
                    is_valued = 'valued' in fmt
                    pts = 0
                    for w in room.all_words:
                        l = len(w)
                        if is_valued: pts += get_valued_word_score(w)
                        elif l <= 4: pts += 1
                        elif l == 5: pts += 2
                        elif l == 6: pts += 3
                        elif l == 7: pts += 5
                        else: pts += 11
                    room.total_points_count = pts
                print(f"[PTS-HARDENER] Room {room_id} Round {room.current_round}: total_points_count={room.total_points_count} words={len(getattr(room,'all_words',set()))} scores={len(getattr(room,'solved_words_with_scores',{}))}")

            words_to_return = []
            word_scores_to_return = {}
            intermission_csw_only = None
            intermission_added = None
            if is_intermission:
                # USER REQUEST: Return completed round words, scores, and min length for Intermission
                cur_min = getattr(room, 'previous_min_length', getattr(room, 'current_min_length', 3))
                display_floor = cur_min

                prev_words = getattr(room, 'previous_all_words', None)
                prev_scores = getattr(room, 'previous_all_word_scores', None)
                if prev_words and len(prev_words) > 0:
                    if isinstance(prev_words, dict):
                        raw_w_list = list(prev_words.keys())
                        word_scores_to_return = prev_words
                    else:
                        raw_w_list = list(prev_words)
                        word_scores_to_return = prev_scores if isinstance(prev_scores, dict) else getattr(room, 'solved_words_with_scores', {})
                else:
                    raw_w_list = list(room.all_words or [])
                    word_scores_to_return = getattr(room, 'solved_words_with_scores', {}) or {}

                words_to_return = list(raw_w_list)

                # RE-SYNC: the intermission shows the COMPLETED round, so compute CSW-only and AW lists
                # directly and authoritatively from words_to_return (<0.05ms set lookup) so stale lists from other boards can never appear.
                if hasattr(word_validator, 'word_validator'):
                    prev_dict_name = str(getattr(room, 'previous_dictionary', None) or getattr(room, 'current_dictionary', 'NWL')).upper()
                    prev_use_aw = bool(getattr(room, 'previous_use_added_words', False)) or '+ AW' in prev_dict_name or '+AW' in prev_dict_name
                    word_validator.word_validator.ensure_csw_loaded()
                    intermission_csw_only = [w for w in words_to_return if len(w) >= display_floor and word_validator.word_validator.is_csw_only(w)]
                    intermission_added = [w for w in words_to_return if len(w) >= display_floor and word_validator.word_validator.is_added_word(w)] if prev_use_aw else []
                    room.previous_csw_only_words = list(intermission_csw_only)
                    room.previous_added_words = list(intermission_added)
                room.previous_total_counts_by_len = {
                    '_round': getattr(room, 'current_round', 1),
                    '_total': len(words_to_return),
                    '_min_len': display_floor,
                    **{str(l): sum(1 for w in words_to_return if len(w) == l) for l in range(1, 31)}
                }

                # Purge scores as well and ensure bonus_word_points strictly matches previous_bonus_word
                prev_bw_san = str(getattr(room, 'previous_bonus_word', None) or getattr(room, 'bonus_word', '') or '').upper().strip()
                if not prev_bw_san:
                    # Check if any word in word_scores_to_return or previous_all_word_scores already had bonus_word_points > 0
                    for _src in [word_scores_to_return, getattr(room, 'previous_all_word_scores', {})]:
                        if isinstance(_src, dict):
                            for _w, _s in _src.items():
                                if isinstance(_s, dict) and _s.get('bonus_word_points', 0) > 0:
                                    prev_bw_san = str(_w).upper().strip()
                                    room.previous_bonus_word = prev_bw_san
                                    break
                        if prev_bw_san:
                            break
                clean_scores = {}
                for w in words_to_return:
                    if w in word_scores_to_return:
                        s_info = word_scores_to_return[w]
                        if isinstance(s_info, dict):
                            s_copy = dict(s_info)
                            cur_bwp = s_copy.get('bonus_word_points', 0)
                            w_up = str(w).upper().strip()
                            if prev_bw_san and w_up == prev_bw_san:
                                needed_bwp = len(w_up)
                                if cur_bwp != needed_bwp:
                                    base = s_copy.get('base', s_copy.get('total', 0) - cur_bwp)
                                    s_copy['base'] = base
                                    s_copy['bonus_word_points'] = needed_bwp
                                    s_copy['total'] = base + needed_bwp + s_copy.get('bonus_letter_points', 0) + s_copy.get('either_or_points', 0)
                            else:
                                if cur_bwp > 0:
                                    s_copy['bonus_word_points'] = 0
                                    base = s_copy.get('base', max(0, s_copy.get('total', 0) - cur_bwp))
                                    s_copy['base'] = base
                                    s_copy['total'] = base + s_copy.get('bonus_letter_points', 0) + s_copy.get('either_or_points', 0)
                            clean_scores[w] = s_copy
                        else:
                            clean_scores[w] = s_info
                word_scores_to_return = clean_scores
            elif is_active:
                # ACTIVE: Provide word scores for total-points calculation client-side
                # (Avoids showing '0 total pts' when total_points_count hasn't been computed yet)
                from game_room import sync_bonus_word_scores
                sync_bonus_word_scores(room)
                word_scores_to_return = getattr(room, 'solved_words_with_scores', {}) or {}
                # ALWAYS provide all_words for instant client-side validation
                words_to_return = list(room.all_words)
                if hasattr(word_validator, 'word_validator'):
                    word_validator.word_validator.ensure_csw_loaded()
                    if (
                        not getattr(room, 'csw_only_words', None)
                        or getattr(room, '_csw_tagged_round', None) != room.current_round
                        or getattr(room, '_csw_tagged_total', None) != len(words_to_return)
                    ):
                        room.csw_only_words = [w for w in words_to_return if word_validator.word_validator.is_csw_only(w)]
                        room.added_words = [w for w in words_to_return if word_validator.word_validator.is_added_word(w)]
                        room._csw_tagged_round = room.current_round
                        room._csw_tagged_total = len(words_to_return)

            # Determine user visibility
            user_id = session.get('user_id')
            requesting_player = room.get_player(user_id) if user_id else None
            
            def get_incremental_data(p):
                """Helper to filter words and calculate score based on time for incremental bots"""
                now = time.time()
                is_cur_active = (room.state == 'active')
                v_words = []
                v_score = 0
                f_bonus = False
                
                is_me = (str(p.user_id) == str(user_id))
                is_shared_mode = (is_fcfs or not is_cur_active)
                
                for w in p.submitted_words:
                    # 1. TIME CHECK: Only skip future-scheduled words for AI bots
                    if p.is_ai and w.get('time', 0) > now:
                        continue
                        
                    # 2. Add to score and bonus status since it has been found
                    pts = w.get('points', 0)
                    v_score += pts
                    if v_score < 0:
                        v_score = 0
                    
                    is_b = (room.bonus_word and w['word'].upper() == room.bonus_word.upper())
                    if is_b: f_bonus = True
                    if is_fcfs and w.get('is_penalty'): continue
                    
                    # 3. VISIBILITY CHECK: Can the current user see the actual text of this word right now?
                    # - If it's me: YES
                    # - If the round is over or it's FCFS: YES
                    # - If it's a bot (or opponent) in an active Accumulative round: NO
                    can_see_text = is_me or is_shared_mode
                    
                    w_copy = dict(w)
                    w_copy['is_bonus'] = is_b
                    w_copy['finder'] = p.username # Guarantee finder name is attached
                    
                    if not can_see_text:
                        # Obfuscate the word so the client knows they scored, but can't see what they found
                        # The client uses '?' to render obfuscated words if we mask it here, or we can just omit 'word'
                        w_copy['word'] = '?' * len(w['word'])
                        w_copy['obfuscated'] = True
                        
                    v_words.append(w_copy)
                    
                return (v_words, v_score, f_bonus)

            # In FCFS, total_words_count should reflect what's left globally
            actual_total = room.total_words_count
            if is_active and is_fcfs:
                actual_total = max(0, room.total_words_count - len(global_found))

            raw_fmt = getattr(room, 'current_board_format', 'Normal')
            is_bonus_format = ('bonus letter' in str(raw_fmt).lower() or str(raw_fmt).lower().strip() == 'bonus')

            # Normalize subanagrams board representation and calculate sequence length
            board_to_send = (getattr(room, 'previous_board', None) or room.board) if is_intermission else room.board
            
            # INTERMISSION INTEGRITY SHIELD: Guarantee displayed board and words match 100%
            if is_intermission and board_to_send and words_to_return and getattr(room, 'game_type', None) != 'subanagrams':
                from game_room import verify_board_words_consistency
                prev_paths = getattr(room, 'previous_all_words_paths', None) or getattr(room, 'all_words_paths', None)
                if not verify_board_words_consistency(board_to_send, words_to_return, prev_paths):
                    print(f"[get_room_state] Detected mismatch between displayed board and all_words during intermission for {room_id}. Auto-healing...")
                    _bg = room_manager.board_generator
                    d_name = getattr(room, 'previous_dictionary', getattr(room, 'current_dictionary', 'NWL'))
                    use_aw = bool(getattr(room, 'previous_use_added_words', False)) or ('+ AW' in str(d_name).upper()) or ('+AW' in str(d_name).upper())
                    solved_words = _bg._solve_board(board_to_send, dictionary=d_name, min_word_length=display_floor, use_added_words=use_aw)
                    words_to_return = list(solved_words.keys())
                    room.previous_all_words = list(words_to_return)
                    room.previous_all_words_paths = dict(solved_words)
                    word_scores_to_return = {w: word_scores_to_return.get(w, 1) for w in words_to_return}
                    if use_aw and hasattr(word_validator, 'word_validator'):
                        intermission_added = [w for w in words_to_return if word_validator.word_validator.is_added_word(w)]
                        room.previous_added_words = list(intermission_added)
                    if hasattr(word_validator, 'word_validator'):
                        word_validator.word_validator.ensure_csw_loaded()
                        intermission_csw_only = [w for w in words_to_return if word_validator.word_validator.is_csw_only(w)]
                        room.previous_csw_only_words = list(intermission_csw_only)

            calc_seq_len = None
            if room.game_type == 'subanagrams':
                if board_to_send and len(board_to_send) > 0:
                    flat = []
                    if isinstance(board_to_send, list):
                        for item in board_to_send:
                            if isinstance(item, list):
                                flat.extend(item)
                            else:
                                flat.append(item)
                    if len(flat) > 10 or len(flat) < 6:
                        target_l = getattr(room, 'previous_sequence_length', None) if is_intermission else getattr(room, 'sequence_length', None)
                        if not target_l or target_l < 6 or target_l > 10:
                            sp_obj = getattr(room, 'frozen_revealed_params', None) or getattr(room, 'spinner_params', {}) or {}
                            target_l = sp_obj.get('sequence_length') if isinstance(sp_obj, dict) else None
                        if not target_l or target_l < 6 or target_l > 10:
                            target_l = 8
                        target_l = max(6, min(10, int(target_l)))
                        if len(flat) >= target_l:
                            flat = flat[:target_l]
                        else:
                            flat = (flat + list("STARLING"))[:target_l]
                    calc_seq_len = len(flat)
                    board_to_send = [flat]
                if is_intermission and is_revealed:
                    sp_obj = getattr(room, 'frozen_revealed_params', None) or getattr(room, 'spinner_params', {}) or {}
                    if isinstance(sp_obj, dict) and sp_obj.get('sequence_length'):
                        calc_seq_len = int(sp_obj.get('sequence_length'))
                if not calc_seq_len or calc_seq_len < 6 or calc_seq_len > 10:
                    calc_seq_len = getattr(room, 'previous_sequence_length', None) if is_intermission else getattr(room, 'sequence_length', None)
                if not calc_seq_len or calc_seq_len < 6 or calc_seq_len > 10:
                    sp_obj = getattr(room, 'frozen_revealed_params', None) or getattr(room, 'spinner_params', {}) or {}
                    calc_seq_len = sp_obj.get('sequence_length') if isinstance(sp_obj, dict) else None
                if not calc_seq_len or calc_seq_len < 6 or calc_seq_len > 10:
                    calc_seq_len = 8
                calc_seq_len = max(6, min(10, int(calc_seq_len)))
            else:
                calc_seq_len = (
                    getattr(room, 'previous_sequence_length', None) or (len(room.previous_board[0]) if (getattr(room, 'previous_board', None) and len(room.previous_board) > 0 and isinstance(room.previous_board[0], list)) else None)
                ) if is_intermission else (
                    (len(room.board[0]) if (getattr(room, 'board', None) and len(room.board) > 0 and isinstance(room.board[0], list)) else getattr(room, 'sequence_length', None))
                )

            # Build snapshot dict under lock (all room.xxx reads happen here)
            snapshot = {
                'room_id': room.room_id,
                'game_type': room.game_type,
                'state': room.state,
                'midnight_reset_occurred': getattr(room, 'midnight_reset_occurred', False),
                'current_round': room.current_round,
                'time_limit': room.time_limit,
                'time_remaining': room.time_remaining,
                'round_end_time': room.round_end_time if room.state == 'active' else 0,
                'intermission_end_time': room.intermission_end_time if room.state == 'intermission' else 0,
                'server_time': time.time(),
                'your_username': (session.get('username') if in_req else None) or (getattr(requesting_player, 'username', None) if requesting_player else None),
                'your_user_id': (session.get('user_id') if in_req else None) or uid,
                'your_rating': user_rating_for_snapshot,
                'board': board_to_send,
                'board_dimensions': room.board_dimensions,
                'bonus_word': (getattr(room, 'previous_bonus_word', None) or room.bonus_word) if is_intermission else room.bonus_word,
                'bonus_cell': (getattr(room, 'previous_bonus_cell', None) if is_intermission else room.bonus_cell),
                'all_words': words_to_return,
                'total_words_count': (room.previous_total_words if is_intermission else actual_total),
                'next_round_total_words_count': getattr(room, 'next_round_total_words_count', 0),
                'initial_total_words': getattr(room, 'initial_total_words', actual_total),
                'total_points_count': (room.previous_total_points if is_intermission else room.total_points_count),
                'total_counts_by_len': (room.previous_total_counts_by_len if is_intermission else getattr(room, 'total_counts_by_len', {})),
                'cell_density': (
                    getattr(requesting_player, 'cell_density', []) if (requesting_player and getattr(requesting_player, 'cell_density', None)) else getattr(room, 'cell_density', [])
                ),
                'max_cell_density': getattr(room, 'max_cell_density', 0),
                'all_word_scores': word_scores_to_return,
                'all_words_paths': (getattr(room, 'previous_all_words_paths', None) or room.all_words_paths) if is_intermission else {},
                'global_found_words': global_found,
                'fcfs_found_words': list(getattr(room, 'fcfs_found_words', [])) if (is_active and is_fcfs) else [],
                'added_words': (intermission_added if intermission_added is not None else (list(room.added_words) if (getattr(room, 'added_words', None) and (getattr(room, 'use_added_words', False) or '+ AW' in str(getattr(room, 'current_dictionary', '')).upper() or '+AW' in str(getattr(room, 'current_dictionary', '')).upper())) else [])),
                'csw_only_words': (intermission_csw_only if intermission_csw_only is not None else (list(room.csw_only_words) if getattr(room, 'csw_only_words', None) else [])),
                'previous_all_words': list(getattr(room, 'previous_all_words', []) or []),
                'previous_all_word_scores': getattr(room, 'previous_all_word_scores', {}) or {},
                'previous_board': getattr(room, 'previous_board', []),
                'previous_csw_only_words': (intermission_csw_only if intermission_csw_only is not None else getattr(room, 'previous_csw_only_words', [])),
                'previous_added_words': (intermission_added if intermission_added is not None else getattr(room, 'previous_added_words', [])),
                'previous_bonus_word': getattr(room, 'previous_bonus_word', ''),
                'previous_dictionary': getattr(room, 'previous_dictionary', 'NWL'),
                'previous_use_added_words': bool(getattr(room, 'previous_use_added_words', False)) or ('+ AW' in str(getattr(room, 'previous_dictionary', '')).upper()) or ('+AW' in str(getattr(room, 'previous_dictionary', '')).upper()),
                'previous_board_format': getattr(room, 'previous_board_format', getattr(room, 'current_board_format', 'Normal')),
                'spinner_params': (
                    getattr(room, 'frozen_revealed_params', None) or getattr(room, 'spinner_params', {}) or {}
                ),
                 'use_added_words': ((bool(getattr(room, 'previous_use_added_words', False)) or '+ AW' in str(getattr(room, 'previous_dictionary', '')).upper() or '+AW' in str(getattr(room, 'previous_dictionary', '')).upper()) if is_intermission else (bool(getattr(room, 'use_added_words', False)) or '+ AW' in str(getattr(room, 'current_dictionary', '')).upper() or '+AW' in str(getattr(room, 'current_dictionary', '')).upper())),
                'current_dictionary': (getattr(room, 'previous_dictionary', None) or getattr(room, 'current_dictionary', 'NWL')) if is_intermission else getattr(room, 'current_dictionary', 'NWL'),
                'current_min_length': getattr(room, 'previous_min_length', room.current_min_length) if is_intermission else room.current_min_length,
                'min_rating': getattr(room, 'min_rating', 0),
                'max_rating': getattr(room, 'max_rating', 9999),
                'current_board_format': getattr(room, 'previous_board_format', room.current_board_format) if is_intermission else room.current_board_format,
                'current_word_count_range': getattr(room, 'current_word_count_range', 'Random'),
                'current_difficulty': getattr(room, 'current_difficulty', None) or 'Medium',
                'current_uniqueness': getattr(room, 'current_uniqueness', None) or 0.0,
                'sequence_length': calc_seq_len,
                'spinner_params_revealed': is_revealed,
                'players': [
                    {
                        'user_id': p.user_id,
                        'username': p.username,
                        'is_ai': p.is_ai,
                        'rating': p.rating,
                        'is_unrated': getattr(p, 'is_unrated', False),
                        'provisional_games': getattr(p, 'provisional_games', 0),
                        'words_count': len(data[0]),
                        'score': data[1],
                        'rating_change': p.rating_change,
                        'found_bonus_word': data[2],
                        'submitted_words': data[0],
                        'previous_submitted_words': p.previous_submitted_words,
                        'invalid_words': p.invalid_words,
                        'input_method': p.input_method,
                        'last_active_age': time.time() - p.last_active,
                        'games_played': p.games_played,
                        'country_flag': p.country_flag,
                        'joined_mid_round': getattr(p, 'joined_mid_round', False),
                        'has_exceptional_round': (getattr(room, 'state', '') == 'intermission' and getattr(p, 'has_exceptional_round', False)),
                        'game_room_chat': getattr(p, 'game_room_chat', True),
                    } for p, data in sorted(
                        [(p, get_incremental_data(p)) for p in room.players], 
                        key=lambda x: (
                            0 if (room.state == 'intermission' and x[1][1] == 0 and len(x[1][0]) == 0 and len(getattr(x[0], 'invalid_words', [])) == 0) else 1,
                            x[1][1],
                            getattr(x[0], 'rating', 1200)
                        ), 
                        reverse=True
                    )
                ],
                'spectators': [
                    {'username': s.username, 'rating': s.rating, 'user_id': s.user_id} for s in room.spectators
                ] if hasattr(room, 'spectators') else [],
                'chat_messages': getattr(room, 'chat_messages', []),
                'last_round_placements': getattr(room, 'last_round_placements', {}),
                'last_round_had_winner': getattr(room, 'last_round_had_winner', None),
                'winners_history': getattr(room, 'winners_history', []),
                'previous_day_history': getattr(room, 'previous_day_history', {}),
                'daily_score_sums': getattr(room, 'daily_score_sums', []) or [] if room.time_limit >= 7200 else [],
                'board_gen_failed': getattr(room, 'board_gen_failed', False),
                'board_gen_error': getattr(room, 'board_gen_error', ''),
                'unscramble': _build_unscramble_payload(
                    room,
                    (session.get('username') if in_req else None) or (getattr(requesting_player, 'username', None) if requesting_player else None)
                ),
            }
        # END LOCK — JSON serialization happens outside to avoid holding lock during encoding
        return snapshot, None

    except Exception as e:
        import traceback
        print(f"ERROR in get_room_state_dict: {e}\n{traceback.format_exc()}")
        return None, (jsonify({'error': 'Server error'}), 500)

@app.route('/api/room/<room_id>/state')
def get_room_state(room_id):
    uid = session.get('user_id') if has_request_context() else None
    is_bg_poll = (request.args.get('bg') == '1') if has_request_context() else False
    snapshot, err = get_room_state_dict(room_id, uid=uid, is_bg_poll=is_bg_poll)
    if err:
        return err
    resp = jsonify(snapshot)
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    return resp


@app.route('/api/room/<room_id>/unscramble/guess', methods=['POST'])
def submit_unscramble_guess(room_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    data = request.get_json(silent=True) or {}
    guess = str(data.get('guess', '') or '').strip().upper()
    if not guess:
        return jsonify({'correct': False, 'message': 'Enter a word'}), 200

    username = session.get('username') or 'Player'
    u_key = username.strip().lower()

    with room._state_lock:
        if room.state != 'intermission' or getattr(room, 'time_limit', 0) >= 7200:
            return jsonify({'correct': False, 'message': 'Intermission ended'}), 200
        u_data = _get_or_build_intermission_unscramble(room)
        if not u_data:
            return jsonify({'correct': False, 'message': 'Not available'}), 200
        start_ts = getattr(room, 'intermission_start_time', 0) or time.time()
        elapsed = max(0.0, time.time() - start_ts)
        if elapsed < 8.0:
            return jsonify({'correct': False, 'message': 'Round not started yet'}), 200
        adj = elapsed - 8.0
        slot_idx = int(adj // 13.0)
        slots = u_data.get('slots', [])
        if slot_idx < 0 or slot_idx >= len(slots):
            return jsonify({'correct': False, 'message': 'Unscramble finished'}), 200
        within = adj % 13.0
        if within >= 10.3:
            return jsonify({'correct': False, 'message': 'Time up for this word'}), 200

        slot = slots[slot_idx]
        if u_key in slot['solved_users']:
            return jsonify({
                'correct': True,
                'already_solved': True,
                'solvers': list(slot['solvers']),
            }), 200

        if guess == slot.get('answer'):
            slot['solved_users'].add(u_key)
            solve_rank = len(slot['solved_users'])
            slot['solvers'].insert(0, {'username': username, 'word': guess, 'rank': solve_rank})
            return jsonify({
                'correct': True,
                'already_solved': False,
                'word': guess,
                'solvers': list(slot['solvers']),
            }), 200

        return jsonify({
            'correct': False,
            'message': 'Incorrect',
            'solvers': list(slot['solvers']),
        }), 200

@app.route('/api/room/<room_id>/propose-board', methods=['POST'])
def propose_board(room_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    data = request.json
    proposed_board = data.get('board')
    username = session.get('username')
    
    if not proposed_board:
        return jsonify({'error': 'No board provided'}), 400
        
    result = room_manager.propose_board(room_id, proposed_board, username)
    return jsonify(result)

@app.route('/api/user/current-room')
def get_user_current_room():
    if 'user_id' not in session:
        return jsonify({'room_id': None})
    
    room_manager.update_presence(session['user_id'])
    session_info = room_manager.find_user_session(session['user_id'])
    
    if session_info and session_info.get('room_id'):
        return jsonify({
            'room_id': session_info['room_id'],
            'game_type': session_info.get('game_type'),
            'board_dimensions': session_info.get('board_dimensions'),
            'time_limit': session_info.get('time_limit')
        })
    
    return jsonify({'room_id': None})

_USER_RATING_CACHE = {}

@app.route('/api/room/<room_id>/chat', methods=['POST'])
def submit_chat_message(room_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
        
    data = request.get_json() or {}
    message = data.get('message', '').strip()
    image = data.get('image')
    
    if not message and not image:
        return jsonify({'error': 'Message or image required'}), 400
        
    # Truncate messages to 1000 characters
    if len(message) > 1000:
        message = message[:1000]
        
    # Optional: Basic validation on image size (length of base64 string) if needed
    if image and len(image) > 2 * 1024 * 1024:
        return jsonify({'error': 'Image too large (max 1.5MB)'}), 400
        
    user_id = session.get('user_id')
    if not user_id:
        return jsonify({'error': 'Not authenticated'}), 401
        
    client_ip = get_client_ip(request)

    # Timeout check
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(user_id, client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Moderator timeout'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.\nReason: {r_text}', 'timed_out': True, 'remaining': rem_str, 'timeout_reason': r_text, 'reason': f'timeout:{rem_str}|{r_text}'}), 403

    # Fast in-memory Flood & spam check on text
    if message:
        is_blocked, spam_msg, is_penalty = check_flood_and_spam(user_id, client_ip, message, context='chat')
        if is_blocked:
            dur_msg = ""
            penalty = None
            if is_penalty:
                penalty = apply_automated_penalty(user_id, session.get('username'), client_ip, reason=spam_msg)
                dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
                return jsonify({
                    'error': f"{spam_msg}.{dur_msg}",
                    'timed_out': True,
                    'remaining': penalty['duration_str'] if penalty else None,
                    'duration_str': penalty['duration_str'] if penalty else None,
                    'timeout_until': penalty['timeout_until'] if penalty else None,
                    'timeout_reason': spam_msg
                }), 400
            return jsonify({'error': spam_msg}), 400

        # Fast local zero-loophole moderation check (< 0.1ms)
        is_bad, bad_reason = check_local_moderation(message)
        if is_bad:
            reason = f"Inappropriate room chat: {bad_reason}"
            penalty = apply_automated_penalty(user_id, session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({
                'error': f"Inappropriate content detected: {bad_reason}.{dur_msg}",
                'timed_out': True,
                'remaining': penalty['duration_str'] if penalty else None,
                'duration_str': penalty['duration_str'] if penalty else None,
                'timeout_until': penalty['timeout_until'] if penalty else None,
                'timeout_reason': reason
            }), 400

    # Image moderation if present (image requires AI inspection)
    if image:
        image_bytes, mime_type = parse_data_url(image)
        moderation_res = moderate_content(text=message, image_bytes=image_bytes, mime_type=mime_type)
        if moderation_res.get("inappropriate"):
            reason = f"Inappropriate room chat image: {moderation_res.get('reason')}"
            penalty = apply_automated_penalty(user_id, session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({
                'error': f"Inappropriate content detected: {moderation_res.get('reason')}.{dur_msg}",
                'timed_out': True,
                'remaining': penalty['duration_str'] if penalty else None,
                'duration_str': penalty['duration_str'] if penalty else None,
                'timeout_until': penalty['timeout_until'] if penalty else None,
                'timeout_reason': reason
            }), 400
    elif message and os.environ.get('GEMINI_API_KEY'):
        # For pure text messages: dispatch Gemini AI check asynchronously to avoid blocking user chat (<0.01ms overhead)
        def _bg_moderate_room_chat(r_id, u_id, u_name, c_ip, msg_text):
            try:
                m_res = moderate_content(text=msg_text)
                if m_res.get("inappropriate"):
                    r_reason = f"Inappropriate room chat: {m_res.get('reason')}"
                    apply_automated_penalty(u_id, u_name, c_ip, reason=r_reason)
                    target_room = room_manager.get_room(r_id)
                    if target_room:
                        with getattr(target_room, '_state_lock', threading.Lock()):
                            target_room.chat_messages = [
                                m for m in target_room.chat_messages
                                if not (m.get('username') == u_name and m.get('message') == msg_text)
                            ]
            except Exception as e:
                print(f"[Moderation] Background room chat moderation exception: {e}")

        bg_t = threading.Thread(
            target=_bg_moderate_room_chat,
            args=(room_id, user_id, session.get('username'), client_ip, message),
            daemon=True
        )
        bg_t.start()
        
    rating = None
    player = room.get_player(user_id)
    if player and getattr(player, 'rating', None) is not None:
        rating = player.rating
    else:
        for s in getattr(room, 'spectators', []):
            if str(getattr(s, 'user_id', '')) == str(user_id) and getattr(s, 'rating', None) is not None:
                rating = s.rating
                break
                
    if rating is None and str(user_id) in _USER_RATING_CACHE:
        rating = _USER_RATING_CACHE[str(user_id)]

    if rating is None:
        try:
            import sqlite3
            conn = sqlite3.connect(DB_PATH, timeout=0.2)
            cursor = conn.execute('SELECT rating FROM users WHERE id = ?', (user_id,))
            row = cursor.fetchone()
            if row and row[0] is not None:
                rating = row[0]
            conn.close()
        except Exception as e:
            pass
            
    if rating is None:
        rating = 1200
    _USER_RATING_CACHE[str(user_id)] = rating

    req_placement = None
    if request.is_json and isinstance(request.json, dict):
        p_val = request.json.get('placement')
        try:
            if p_val is not None:
                req_placement = int(p_val)
                if req_placement <= 0:
                    req_placement = None
        except (ValueError, TypeError):
            req_placement = None
        
    room.add_chat_message(session['username'], message, image=image, rating=rating, placement=req_placement)
    room.update_player_activity(session['user_id'], is_user_interaction=True)
    
    return jsonify({
        'success': True,
        'chat_messages': room.chat_messages
    })

@app.route('/room/<room_id>/submit_word', methods=['POST'])
def submit_word(room_id):
    user_id = session.get('user_id')
    if not user_id:
        return jsonify({'error': 'Not authenticated'}), 401
    
    # Timeout check
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(user_id)
    if is_to:
        r_text = reason_val or 'Moderator timeout'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.', 'timed_out': True, 'remaining': rem_str, 'timeout_reason': r_text, 'reason': f'timeout:{rem_str}|{r_text}'}), 403
    
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
        
    data = request.get_json()
    word = data.get('word', '').strip()
    input_method = data.get('input_method')
    path = data.get('path') # List of [r, c] pairs from Mouse/Touch

    print(f"[Submit-Diag] User {user_id} submitting word '{word}' for room {room_id}")
    
    # Update input method if provided
    if input_method:
        player = room.get_player(user_id)
        if player:
            player.input_method = input_method
            
    try:
        _sw_t0 = time.time()
        acquired = room._state_lock.acquire(timeout=6.0)
        _sw_acq_ms = (time.time() - _sw_t0) * 1000
        if not acquired:
            print(f"[SW-TIMING] LOCK FAIL after {_sw_acq_ms:.0f}ms word='{word}' room={room_id}")
            return jsonify({'success': False, 'message': 'Server busy, please retry', 'retry': True}), 503
        print(f"[SW-TIMING] lock acquired after {_sw_acq_ms:.0f}ms word='{word}'")
        try:
            _sw_t1 = time.time()
            success, message, points, final_word = room.submit_word(user_id, word, path=path)
            print(f"[SW-TIMING] submit_word() done in {(time.time()-_sw_t1)*1000:.0f}ms result={success} msg='{message}'")
        finally:
            room._state_lock.release()
    except Exception as e:
        import traceback
        with open(DEBUG_FLOW_PATH, 'a') as f:
            f.write(f"[Submit-Error] Room: {room_id} | Error: {e}\n{traceback.format_exc()}\n")
        return jsonify({'success': False, 'message': f'Server Error: {str(e)}'}), 500
    
    # Refresh activity on any submission attempt (valid or not)
    room.update_player_activity(user_id, is_user_interaction=True)
    
    player = room.get_player(user_id)
    new_score = player.score if player else 0
    last_sub = (player.submitted_words[-1] if (player and player.submitted_words) else {})
    score_details = last_sub.get('score_details', {}) if isinstance(last_sub, dict) else {}
    bw_str = str(getattr(room, 'bonus_word', '') or '').strip().upper()
    is_bonus = bool(final_word and bw_str and final_word.strip().upper() == bw_str)
    returned_path = path
    if success and not returned_path:
        returned_path = (last_sub.get('path') if isinstance(last_sub, dict) else None) or (room.all_words_paths.get(final_word) if (final_word and getattr(room, 'all_words_paths', None)) else None)

    is_penalty_sub = bool(points < 0 or (isinstance(last_sub, dict) and last_sub.get('is_penalty')) or ('PENALTY' in str(message).upper()))

    return jsonify({
        'success': success, 
        'message': message,
        'points': points,
        'word': final_word,
        'is_bonus': is_bonus,
        'is_penalty': is_penalty_sub,
        'new_score': new_score,
        'score_details': score_details,
        'path': returned_path,
        'cell_density': (getattr(player, 'cell_density', None) if (player and getattr(player, 'cell_density', None)) else getattr(room, 'cell_density', None)),
        'max_cell_density': getattr(room, 'max_cell_density', 0)
    })

@app.route('/room/<room_id>/update_input_method', methods=['POST'])
def update_input_method(room_id):
    user_id = session.get('user_id')
    if not user_id:
        return jsonify({'error': 'Not authenticated'}), 401
        
    data = request.get_json()
    input_method = data.get('input_method')
    
    room = room_manager.get_room(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
        
    player = room.get_player(user_id)
    if player:
        # STRICT GUARD: Only update input method during an active round.
        # Preserve the word submission method all throughout intermission.
        if getattr(room, 'state', None) != 'active':
            return jsonify({'success': False, 'message': 'Cannot update input method outside active round'}), 200
        player.input_method = input_method
        room.update_player_activity(user_id)
        return jsonify({'success': True})
        
    return jsonify({'error': 'Player not found'}), 404

# Definitions and Pronunciations Cache
import collections

class DefinitionsProxy(dict):
    """
    High-performance on-demand definitions cache backed by SQLite.
    Maintains an in-memory LRU cache of recently accessed words (max 10,000 items, ~2MB RAM)
    instead of allocating 827,000 strings in RAM (~1.8GB).
    """
    def __init__(self, db_path):
        super().__init__()
        self.db_path = db_path
        self._lru = collections.OrderedDict()
        self._max_lru = 10000
        self._lock = threading.Lock()
        self._count_cache = None
        self._last_count_time = 0

    def get(self, key, default=None):
        if not key or not isinstance(key, str):
            return default
        w = key.strip().upper()
        with self._lock:
            if w in self._lru:
                self._lru.move_to_end(w)
                return self._lru[w]
        try:
            conn = sqlite3.connect(self.db_path, timeout=1.0)
            cur = conn.cursor()
            cur.execute("SELECT definition FROM wiktionary_definitions WHERE word = ? LIMIT 1;", (w,))
            row = cur.fetchone()
            conn.close()
            if row and row[0]:
                defn = row[0].strip()
                with self._lock:
                    self._lru[w] = defn
                    if len(self._lru) > self._max_lru:
                        self._lru.popitem(last=False)
                return defn
        except Exception:
            pass
        return default

    def __getitem__(self, key):
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return val

    def __setitem__(self, key, value):
        if not key or not isinstance(key, str):
            return
        w = key.strip().upper()
        d = str(value).strip() if value else ''
        with self._lock:
            self._lru[w] = d
            if len(self._lru) > self._max_lru:
                self._lru.popitem(last=False)
        try:
            conn = sqlite3.connect(self.db_path, timeout=2.0)
            cur = conn.cursor()
            cur.execute("INSERT OR REPLACE INTO wiktionary_definitions (word, definition) VALUES (?, ?);", (w, d))
            conn.commit()
            conn.close()
            self._count_cache = None
        except Exception:
            pass

    def __contains__(self, key):
        if not key or not isinstance(key, str):
            return False
        w = key.strip().upper()
        with self._lock:
            if w in self._lru:
                return True
        try:
            conn = sqlite3.connect(self.db_path, timeout=1.0)
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM wiktionary_definitions WHERE word = ? LIMIT 1;", (w,))
            row = cur.fetchone()
            conn.close()
            return bool(row)
        except Exception:
            return False

    def pop(self, key, default=None):
        if not key or not isinstance(key, str):
            return default
        w = key.strip().upper()
        val = None
        with self._lock:
            val = self._lru.pop(w, None)
        try:
            conn = sqlite3.connect(self.db_path, timeout=2.0)
            cur = conn.cursor()
            cur.execute("DELETE FROM wiktionary_definitions WHERE word = ?;", (w,))
            conn.commit()
            conn.close()
            self._count_cache = None
        except Exception:
            pass
        return val or default

    def __len__(self):
        now = time.time()
        if self._count_cache is not None and (now - self._last_count_time < 60):
            return self._count_cache
        try:
            conn = sqlite3.connect(self.db_path, timeout=1.0)
            cur = conn.cursor()
            cur.execute("SELECT count(*) FROM wiktionary_definitions;")
            cnt = cur.fetchone()[0]
            conn.close()
            self._count_cache = cnt
            self._last_count_time = now
            return cnt
        except Exception:
            return len(self._lru)

    def keys(self):
        try:
            conn = sqlite3.connect(self.db_path, timeout=2.0)
            cur = conn.cursor()
            cur.execute("SELECT word FROM wiktionary_definitions;")
            words = [r[0] for r in cur.fetchall()]
            conn.close()
            return words
        except Exception:
            return list(self._lru.keys())

    def items(self):
        try:
            conn = sqlite3.connect(self.db_path, timeout=2.0)
            cur = conn.cursor()
            cur.execute("SELECT word, definition FROM wiktionary_definitions;")
            res = cur.fetchall()
            conn.close()
            return res
        except Exception:
            return list(self._lru.items())

    def values(self):
        try:
            conn = sqlite3.connect(self.db_path, timeout=2.0)
            cur = conn.cursor()
            cur.execute("SELECT definition FROM wiktionary_definitions;")
            res = [r[0] for r in cur.fetchall()]
            conn.close()
            return res
        except Exception:
            return list(self._lru.values())

    def __iter__(self):
        return iter(self.keys())

DEFINITIONS_CACHE = None
DEFINITIONS_PATH = None
PRONUNCIATIONS_CACHE = None
WORDS_MISSING_DEFINITIONS = None
NEGATIVE_DEFINITIONS_CACHE = set()

def load_definitions():
    global DEFINITIONS_CACHE, DEFINITIONS_PATH, WORDS_MISSING_DEFINITIONS, NEGATIVE_DEFINITIONS_CACHE
    # Load fast rejection cache for words missing definitions
    if WORDS_MISSING_DEFINITIONS is None:
        WORDS_MISSING_DEFINITIONS = set()
        missing_paths = [
            os.path.join(os.path.dirname(__file__), 'dictionaries', 'words_missing_definitions.txt'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'words_missing_definitions.txt'),
        ]
        for mp in missing_paths:
            if os.path.exists(mp):
                try:
                    with open(mp, 'r', encoding='utf-8', errors='ignore') as mf:
                        for line in mf:
                            line = line.strip().upper()
                            if line and not line.startswith('#') and not line.startswith('=') and 'WORDS)' not in line:
                                WORDS_MISSING_DEFINITIONS.add(line)
                    print(f"Loaded {len(WORDS_MISSING_DEFINITIONS)} words missing definitions into fast rejection cache")
                    break
                except Exception as ex:
                    print(f"Error loading words_missing_definitions: {ex}")

    # Skip reload only if cache is already populated
    if DEFINITIONS_CACHE is not None:
        return

    DEFINITIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'Definitions.txt')

    try:
        print(f"[Definitions] Initializing on-demand SQLite definitions proxy from {DB_PATH}...")
        DEFINITIONS_CACHE = DefinitionsProxy(DB_PATH)
        print(f"[Definitions] Initialized on-demand definitions proxy ({len(DEFINITIONS_CACHE):,} definitions available in database)")
    except Exception as e:
        print(f"[Definitions] Error initializing DefinitionsProxy: {e}")
        DEFINITIONS_CACHE = {}

def load_pronunciations():
    global PRONUNCIATIONS_CACHE
    if PRONUNCIATIONS_CACHE is not None:
        return

    PRONUNCIATIONS_CACHE = {}
    pron_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'pronunciations.txt')
    
    if not os.path.exists(pron_path):
        print(f"Pronunciations file not found at {pron_path}")
        return

    try:
        print(f"Loading pronunciations from {pron_path}...")
        with open(pron_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.split(' - ', 1)
                if len(parts) == 2:
                    word = parts[0].strip().upper()
                    pron = parts[1].strip()
                    PRONUNCIATIONS_CACHE[word] = pron
        print(f"Loaded {len(PRONUNCIATIONS_CACHE)} pronunciations")
    except Exception as e:
        print(f"Error loading pronunciations: {e}")
        PRONUNCIATIONS_CACHE = {}

import re

def extract_target_word(definition_text):
    if not definition_text:
        return None
    text = definition_text.strip()
    
    # 1. plural of
    m = re.search(r'(?i)\bplural of\s+([a-zA-Z\-]+)', text)
    if m:
        return m.group(1).upper()
        
    # 2. verb conjugation of (past, participle, third person)
    m = re.search(r'(?i)\b(?:present participle|past participle|past tense|past|third-person singular present|third-person singular|conjugation)\s+of\s+([a-zA-Z\-]+)', text)
    if m:
        return m.group(1).upper()
        
    # 3. alternative form of
    m = re.search(r'(?i)\balternative\s+(?:form|spelling)\s+of\s+([a-zA-Z\-]+)', text)
    if m:
        return m.group(1).upper()
        
    return None

def clean_def_text(def_text):
    pos = 'n'
    # Strip any leading (noun) tag
    def_text = re.sub(r'^\s*\(noun\)\s*', '', def_text.strip(), flags=re.IGNORECASE)
    
    # Default POS detection based on leading tag
    m = re.match(r'^\s*\((noun|verb|adjective|adverb|pronoun|preposition|conjunction|interjection)\)\s*(.*)', def_text, re.IGNORECASE)
    if m:
        pos_str = m.group(1).lower()
        if pos_str == 'noun': pos = 'n'
        elif pos_str == 'verb': pos = 'v'
        elif pos_str == 'adjective': pos = 'adj'
        elif pos_str == 'adverb': pos = 'adv'
        else: pos = pos_str[:3]
        def_text = m.group(2)
    
    # Clean up trailing bracket tags and extract POS if not already set by leading tag
    m_bracket = re.search(r'\s*\[([a-z]+)(?:\s+[^\]]*)?\]\s*$', def_text, re.IGNORECASE)
    if m_bracket:
        bracket_pos = m_bracket.group(1).lower()
        if pos == 'n' and bracket_pos in ('adj', 'v', 'adv', 'interj', 'n', 'prep', 'conj'):
            pos = bracket_pos
        def_text = def_text[:m_bracket.start()].strip()
    # Clean up trailing periods
    def_text = def_text.rstrip('.')
    return def_text.strip(), pos

_FOREIGN_GRAMMAR_STUB_RE = re.compile(
    r'(?i)^(?:\([^)]+\)\s*)?(?:inflection\s+of\b|(?:indefinite\s+)?(?:nominative|vocative|genitive|dative|ablative|accusative|instrumental|locative)(?:/(?:nominative|vocative|genitive|dative|ablative|accusative|instrumental|locative))*\s+(?:feminine\s+|masculine\s+|neuter\s+)?(?:singular|plural)\b)'
)

def _is_foreign_grammar_stub(text):
    if not text:
        return False
    return bool(_FOREIGN_GRAMMAR_STUB_RE.search(text.strip()))

def lookup_raw_definition_online(word_upper):
    import concurrent.futures
    import urllib.request, urllib.parse, json, re, html

    def _fetch_wiktionary():
        try:
            def _fetch_wiktionary_term(term):
                url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{urllib.parse.quote(term)}"
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'MorphemeApp/1.0 (jeff@morpheme.games) Python-urllib'}
                )
                with urllib.request.urlopen(req, timeout=1.2) as response:
                    api_data = json.loads(response.read().decode('utf-8'))
                    if isinstance(api_data, dict):
                        entries = api_data.get("en")
                        if not entries:
                            for lang_code, lang_items in api_data.items():
                                if isinstance(lang_items, list) and lang_items:
                                    entries = lang_items
                                    break
                        if entries:
                            def_parts = []
                            for item in entries:
                                part_of_speech = item.get("partOfSpeech", "")
                                if part_of_speech.lower() == 'proper noun':
                                    continue
                                for d in item.get("definitions", []):
                                    text = d.get("definition", "")
                                    text = re.sub(r"<[^>]+>", "", text)
                                    text = re.sub(r"\s+", " ", text).strip()
                                    text = html.unescape(text)
                                    if text:
                                        if _AW_DISALLOWED_PROPER_NOUN_REGEX.search(text):
                                            continue
                                        if _is_foreign_grammar_stub(text):
                                            continue
                                        if part_of_speech.lower() == 'noun':
                                            def_parts.append(text)
                                        else:
                                            def_parts.append(f"({part_of_speech}) {text}")
                            if def_parts:
                                return "; ".join(def_parts)
                return None

            result = _fetch_wiktionary_term(word_upper.lower())
            if result:
                m_case = re.search(r'alternative\s+(?:letter-case\s+)?(?:form|spelling)\s+of\s+([a-zA-Z\-]+)', result, re.IGNORECASE)
                if m_case:
                    target_word = m_case.group(1).strip()
                    target_def = _fetch_wiktionary_term(target_word)
                    if not target_def and target_word.lower() != target_word:
                        target_def = _fetch_wiktionary_term(target_word.capitalize())
                    if target_def and not re.search(r'alternative\s+(?:letter-case\s+)?(?:form|spelling)\s+of\b', target_def, re.IGNORECASE):
                        result = target_def
            return result
        except Exception:
            return None

    def _fetch_freedict():
        try:
            url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{word_upper.lower()}"
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            )
            with urllib.request.urlopen(req, timeout=0.8) as response:
                api_data = json.loads(response.read().decode('utf-8'))
                if isinstance(api_data, list) and len(api_data) > 0:
                    meanings = api_data[0].get('meanings', [])
                    def_parts = []
                    for m in meanings:
                        part_of_speech = m.get('partOfSpeech', '')
                        defs = m.get('definitions', [])
                        if defs:
                            first_def = defs[0].get('definition', '')
                            if first_def:
                                if part_of_speech.lower() == 'noun':
                                    def_parts.append(first_def)
                                else:
                                    def_parts.append(f"({part_of_speech}) {first_def}")
                    if def_parts:
                        return "; ".join(def_parts)
        except Exception:
            pass
        return None

    def _fetch_datamuse():
        try:
            url = f"https://api.datamuse.com/words?sp={word_upper.lower()}&md=d"
            req = urllib.request.Request(url, headers={'User-Agent': 'MorphemeApp/1.0'})
            with urllib.request.urlopen(req, timeout=1.0) as response:
                api_data = json.loads(response.read().decode('utf-8'))
                if isinstance(api_data, list):
                    for item in api_data:
                        if item.get('word', '').lower() == word_upper.lower() and 'defs' in item:
                            def_parts = []
                            for d_str in item['defs']:
                                parts = d_str.split('\t', 1)
                                if len(parts) == 2:
                                    pos_code, def_text = parts
                                    def_text = def_text.strip().rstrip('.')
                                    if pos_code == 'n': def_parts.append(def_text)
                                    elif pos_code == 'v': def_parts.append(f"(verb) {def_text}")
                                    elif pos_code == 'adj': def_parts.append(f"(adjective) {def_text}")
                                    elif pos_code == 'adv': def_parts.append(f"(adverb) {def_text}")
                                    else: def_parts.append(def_text)
                            if def_parts:
                                return "; ".join(def_parts)
        except Exception:
            pass
        return None

    # Run Wiktionary, Free Dictionary, and Datamuse in parallel for fast resolution
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        fut_wiki = executor.submit(_fetch_wiktionary)
        fut_free = executor.submit(_fetch_freedict)
        fut_dm = executor.submit(_fetch_datamuse)
        for fut in (fut_wiki, fut_free, fut_dm):
            try:
                res = fut.result(timeout=1.6)
                if res:
                    return res
            except Exception:
                pass

    # 4. Web Search / Gemini AI Fallback
    try:
        web_def = lookup_web_search_definition(word_upper)
        if web_def:
            return web_def
    except Exception:
        pass

    return None

_WIKI_DB_CACHE = {}
_WIKI_DB_LOCAL = threading.local()

def get_wiki_db_cursor():
    cur = getattr(_WIKI_DB_LOCAL, 'cursor', None)
    if cur is None:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        _WIKI_DB_LOCAL.conn = conn
        _WIKI_DB_LOCAL.cursor = conn.cursor()
        cur = _WIKI_DB_LOCAL.cursor
    return cur

def lookup_wiki_definition_from_db(word):
    if not word:
        return None
    w_upper = word.upper().strip()
    if w_upper in _WIKI_DB_CACHE:
        return _WIKI_DB_CACHE[w_upper]
    try:
        cur = get_wiki_db_cursor()
        cur.execute("SELECT definition FROM wiktionary_definitions WHERE word = ?;", (w_upper,))
        row = cur.fetchone()
        res = row[0] if row else None
        if len(_WIKI_DB_CACHE) >= 50000:
            _WIKI_DB_CACHE.clear()
        _WIKI_DB_CACHE[w_upper] = res
        return res
    except Exception as e:
        try:
            conn = sqlite3.connect(DB_PATH, timeout=10)
            _WIKI_DB_LOCAL.conn = conn
            _WIKI_DB_LOCAL.cursor = conn.cursor()
            _WIKI_DB_LOCAL.cursor.execute("SELECT definition FROM wiktionary_definitions WHERE word = ?;", (w_upper,))
            row = _WIKI_DB_LOCAL.cursor.fetchone()
            res = row[0] if row else None
            if len(_WIKI_DB_CACHE) >= 50000:
                _WIKI_DB_CACHE.clear()
            _WIKI_DB_CACHE[w_upper] = res
            return res
        except Exception:
            pass
        print(f"[Definitions] Error querying local wiki definition: {e}")
    return None

def get_definition_cached_or_online(w, allow_online=True):
    global DEFINITIONS_CACHE, WORDS_MISSING_DEFINITIONS, NEGATIVE_DEFINITIONS_CACHE
    if not DEFINITIONS_CACHE:
        load_definitions()
    d = DEFINITIONS_CACHE.get(w)
    if d:
        return d
    if WORDS_MISSING_DEFINITIONS and w in WORDS_MISSING_DEFINITIONS:
        return None
    if NEGATIVE_DEFINITIONS_CACHE and w in NEGATIVE_DEFINITIONS_CACHE:
        return None
    d = lookup_wiki_definition_from_db(w)
    if not d and allow_online:
        d = lookup_raw_definition_online(w)
        if d:
            try:
                conn = sqlite3.connect(DB_PATH, timeout=5)
                with conn:
                    conn.execute("INSERT OR REPLACE INTO wiktionary_definitions (word, definition) VALUES (?, ?);", (w.upper(), d))
                conn.close()
            except Exception as e:
                print(f"[Definitions] Error caching wiki definition to DB: {e}")
        else:
            if len(NEGATIVE_DEFINITIONS_CACHE) < 50000:
                NEGATIVE_DEFINITIONS_CACHE.add(w)
    if d:
        DEFINITIONS_CACHE[w] = d
    elif allow_online:
        if len(NEGATIVE_DEFINITIONS_CACHE) < 50000:
            NEGATIVE_DEFINITIONS_CACHE.add(w)
    return d

def get_definition_cached_or_online_with_guess(w, allow_online=True):
    global DEFINITIONS_CACHE, WORDS_MISSING_DEFINITIONS, NEGATIVE_DEFINITIONS_CACHE
    d = get_definition_cached_or_online(w, allow_online=allow_online)
    if d:
        return d
    if WORDS_MISSING_DEFINITIONS and w in WORDS_MISSING_DEFINITIONS:
        return None
    if NEGATIVE_DEFINITIONS_CACHE and w in NEGATIVE_DEFINITIONS_CACHE:
        return None
        
    def _local_lookup(root):
        global DEFINITIONS_CACHE, WORDS_MISSING_DEFINITIONS, NEGATIVE_DEFINITIONS_CACHE
        if DEFINITIONS_CACHE and root in DEFINITIONS_CACHE:
            return DEFINITIONS_CACHE[root]
        if WORDS_MISSING_DEFINITIONS and root in WORDS_MISSING_DEFINITIONS:
            return None
        if NEGATIVE_DEFINITIONS_CACHE and root in NEGATIVE_DEFINITIONS_CACHE:
            return None
        res = lookup_wiki_definition_from_db(root)
        if not res and allow_online:
            res = get_definition_cached_or_online(root, allow_online=True)
        return res

    # 1. Plurals ending in -NESSES -> plural of {root}ness
    if w.endswith('NESSES'):
        r = w[:-2]
        if _local_lookup(r):
            DEFINITIONS_CACHE[w] = f"plural of {r.lower()}"
            return DEFINITIONS_CACHE[w]

    # 2. Plurals ending in -IES -> plural of {root}ie or {root}y
    if w.endswith('IES') and len(w) > 4:
        r_ie = w[:-1]
        r_y = w[:-3] + 'Y'
        d_ie = _local_lookup(r_ie)
        d_y = _local_lookup(r_y)
        if d_ie and (not d_y or _is_pure_adjective_def(d_y)):
            DEFINITIONS_CACHE[w] = f"plural of {r_ie.lower()}"
            return DEFINITIONS_CACHE[w]
        if d_y:
            DEFINITIONS_CACHE[w] = f"plural of {r_y.lower()}"
            return DEFINITIONS_CACHE[w]
        if d_ie:
            DEFINITIONS_CACHE[w] = f"plural of {r_ie.lower()}"
            return DEFINITIONS_CACHE[w]

    # 3. Standard Plurals
    if w.endswith('S') and not w.endswith('SS') and not w.endswith('US') and not w.endswith('IS') and not w.endswith('AS'):
        # Try stripping 'S'
        r = w[:-1]
        if _local_lookup(r):
            DEFINITIONS_CACHE[w] = f"plural of {r.lower()}"
            return DEFINITIONS_CACHE[w]
            
        # Try stripping 'ES'
        if w.endswith('ES'):
            r2 = w[:-2]
            if _local_lookup(r2):
                DEFINITIONS_CACHE[w] = f"plural of {r2.lower()}"
                return DEFINITIONS_CACHE[w]
            # -ES -> -IS (e.g. CRISES -> CRISIS, THESES -> THESIS, AXES -> AXIS, SYNOPSES -> SYNOPSIS)
            r_is = w[:-2] + 'IS'
            if _local_lookup(r_is):
                DEFINITIONS_CACHE[w] = f"plural of {r_is.lower()}"
                return DEFINITIONS_CACHE[w]

    # 3b. Classical Latin/Greek Plurals (-I -> -US, -AE -> -A, -A -> -UM/-ON, -ICES -> -EX/-IX)
    if w.endswith('I') and len(w) > 3 and not w.endswith('AI'):
        # -I -> -US (e.g. LOCHI -> LOCHUS, CACTI -> CACTUS, ALUMNI -> ALUMNUS, FUNGI -> FUNGUS, SYLLABI -> SYLLABUS)
        r_us = w[:-1] + 'US'
        if _local_lookup(r_us):
            DEFINITIONS_CACHE[w] = f"plural of {r_us.lower()}"
            return DEFINITIONS_CACHE[w]

    if w.endswith('AE') and len(w) > 3:
        # -AE -> -A (e.g. LARVAE -> LARVA, ALGAE -> ALGA, NEBULAE -> NEBULA)
        r_a = w[:-1]
        if _local_lookup(r_a):
            DEFINITIONS_CACHE[w] = f"plural of {r_a.lower()}"
            return DEFINITIONS_CACHE[w]

    if w.endswith('A') and len(w) > 4:
        # -A -> -UM (e.g. STRATA -> STRATUM, BACTERIA -> BACTERIUM, DATA -> DATUM)
        # -A -> -ON (e.g. CRITERIA -> CRITERION, PHENOMENA -> PHENOMENON)
        for r_cand in [w[:-1] + 'UM', w[:-1] + 'ON']:
            if _local_lookup(r_cand):
                DEFINITIONS_CACHE[w] = f"plural of {r_cand.lower()}"
                return DEFINITIONS_CACHE[w]

    if w.endswith('ICES') and len(w) > 5:
        # -ICES -> -EX / -IX (e.g. VERTICES -> VERTEX, APICES -> APEX, MATRICES -> MATRIX, INDICES -> INDEX)
        for r_cand in [w[:-4] + 'EX', w[:-4] + 'IX']:
            if _local_lookup(r_cand):
                DEFINITIONS_CACHE[w] = f"plural of {r_cand.lower()}"
                return DEFINITIONS_CACHE[w]

    # 4. -NESS (The quality or state of being ...)
    if w.endswith('NESS') and len(w) > 5:
        candidates = [w[:-4]]
        if candidates[0].endswith('I'):
            candidates.append(candidates[0][:-1] + 'Y')
        candidates.append(w[:-4] + 'E')
        for cand in candidates:
            r_def = _local_lookup(cand)
            if r_def:
                clean, _ = clean_def_text(r_def)
                DEFINITIONS_CACHE[w] = f"The quality, state, or condition of being {cand.lower()} ({clean})."
                return DEFINITIONS_CACHE[w]

    # 5. -LY / -ILY (In a ... manner / Pertaining to ...)
    if w.endswith('LY') and len(w) > 3:
        candidates = []
        if w.endswith('ILY') and len(w) > 4:
            candidates.append(w[:-3] + 'Y')
        # Check -LE words first (e.g. dingle -> dingly, subtle -> subtly, gentle -> gently)
        if len(w) > 4 and w.endswith(('GLY', 'BLY', 'PLY', 'TLY', 'KLY', 'DLY')):
            candidates.append(w[:-2] + 'E')
        candidates.append(w[:-2])
        if w[:-2] + 'E' not in candidates:
            candidates.append(w[:-2] + 'E')
        for cand in candidates:
            r_def = _local_lookup(cand)
            if r_def:
                clean, pos = clean_def_text(r_def)
                if pos == 'n' and not cand.endswith(('UTE', 'IVE', 'ABLE', 'IBLE', 'FUL', 'LESS', 'OUS', 'IC', 'ENT', 'ANT', 'ARY', 'ORY')):
                    DEFINITIONS_CACHE[w] = f"(adjective) Pertaining to, resembling, or abounding in {cand.lower()}s ({clean})."
                else:
                    DEFINITIONS_CACHE[w] = f"(adverb) In a {cand.lower()} manner ({clean})."
                return DEFINITIONS_CACHE[w]

    # 6. -LIKE (Resembling or characteristic of ...)
    if w.endswith('LIKE') and len(w) > 5:
        cand = w[:-4]
        r_def = _local_lookup(cand)
        if r_def:
            clean, _ = clean_def_text(r_def)
            DEFINITIONS_CACHE[w] = f"Resembling, characteristic of, or typical of a {cand.lower()} ({clean})."
            return DEFINITIONS_CACHE[w]

    # 7. -LESS (Lacking or destitute of ...)
    if w.endswith('LESS') and len(w) > 5:
        cand = w[:-4]
        r_def = _local_lookup(cand)
        if r_def:
            clean, _ = clean_def_text(r_def)
            DEFINITIONS_CACHE[w] = f"Lacking, destitute of, or free from {cand.lower()} ({clean})."
            return DEFINITIONS_CACHE[w]

    # 8. -FUL (Characterized by or full of ...)
    if w.endswith('FUL') and len(w) > 4:
        cand = w[:-3]
        r_def = _local_lookup(cand)
        if r_def:
            clean, _ = clean_def_text(r_def)
            DEFINITIONS_CACHE[w] = f"Characterized by, full of, or tending toward {cand.lower()} ({clean})."
            return DEFINITIONS_CACHE[w]

    # 9. -ED (simple past and past participle of ...)
    if w.endswith('ED') and len(w) > 3:
        candidates = [w[:-2], w[:-1]]
        if len(w) > 4 and w[-3] == w[-4]: # doubled consonant e.g. BAGGED -> BAG
            candidates.append(w[:-3])
        if w.endswith('IED') and len(w) > 4: # e.g. CARRIED -> CARRY
            candidates.append(w[:-3] + 'Y')
        for cand in candidates:
            if _local_lookup(cand):
                DEFINITIONS_CACHE[w] = f"(verb) simple past and past participle of {cand.lower()}"
                return DEFINITIONS_CACHE[w]

    # 10. -ING (present participle and gerund of ...)
    if w.endswith('ING') and len(w) > 4:
        candidates = [w[:-3], w[:-3] + 'E']
        if len(w) > 5 and w[-4] == w[-5]: # doubled consonant e.g. BAGGING -> BAG
            candidates.append(w[:-4])
        if w.endswith('YING') and len(w) > 5: # e.g. TYING -> TIE
            candidates.append(w[:-4] + 'IE')
        for cand in candidates:
            if _local_lookup(cand):
                DEFINITIONS_CACHE[w] = f"(verb) present participle and gerund of {cand.lower()}"
                return DEFINITIONS_CACHE[w]

    return None

def remove_duplicate_parentheticals(text):
    if not text or '(' not in text:
        return text
    spans = []
    depth = 0
    start = -1
    for i, c in enumerate(text):
        if c == '(':
            if depth == 0:
                start = i
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0 and start != -1:
                spans.append((start, i + 1))
                start = -1

    if len(spans) < 2:
        return text

    to_remove = []
    for i in range(len(spans)):
        s1, e1 = spans[i]
        c1 = text[s1+1:e1-1].strip().rstrip('.').strip().lower()
        c1_core = re.sub(r'\[[a-z]+[^\]]*\]', '', c1).strip()
        c1_core = re.sub(r'^\([^)]*\)\s*', '', c1_core).strip()
        for j in range(i + 1, len(spans)):
            s2, e2 = spans[j]
            c2 = text[s2+1:e2-1].strip().rstrip('.').strip().lower()
            c2_core = re.sub(r'\[[a-z]+[^\]]*\]', '', c2).strip()
            c2_core = re.sub(r'^\([^)]*\)\s*', '', c2_core).strip()
            if c1 == c2 or (len(c2_core) >= 8 and (c2_core in c1 or c1_core in c2)):
                to_remove.append((s2, e2))

    if not to_remove:
        return text

    res = text
    for start, end in sorted(to_remove, key=lambda x: x[0], reverse=True):
        res = res[:start] + res[end:]
    return re.sub(r'\s+', ' ', res).strip()

def deduplicate_repeated_text(text):
    if not text:
        return text
    text = remove_duplicate_parentheticals(text)
    
    # Check if trailing parenthetical repeats text earlier in the definition
    m = re.search(r'\s*\(([^()]+)\)\s*$', text)
    if m:
        p_text = m.group(1).strip()
        before = text[:m.start()].strip()
        p_cmp = re.sub(r'\[[a-z]+[^\]]*\]', '', p_text, flags=re.I).strip().rstrip('.').strip()
        before_cmp = re.sub(r'\[[a-z]+[^\]]*\]', '', before, flags=re.I).strip().rstrip('.').strip()
        if len(p_cmp) >= 5 and p_cmp.lower() in before_cmp.lower():
            text = before

    s = text.strip()
    half = len(s) // 2
    if len(s) >= 20:
        first_half = s[:half].strip().rstrip('.')
        second_half = s[half:].strip().rstrip('.')
        if first_half.lower() == second_half.lower():
            return s[:half].strip()
    return text.strip()

def format_resolved_definition(word_upper, visited=None, allow_online=True):
    if visited is None:
        visited = set()
    if word_upper in visited:
        return None
    visited.add(word_upper)

    raw = get_definition_cached_or_online_with_guess(word_upper, allow_online=allow_online)
    if not raw:
        return None

    is_official_dict_word = bool(DEFINITIONS_CACHE and word_upper in DEFINITIONS_CACHE and word_upper not in getattr(word_validator, 'added_words', set()))
    if not is_official_dict_word and _AW_DISALLOWED_PROPER_NOUN_REGEX.search(raw):
        if allow_online:
            web_def = lookup_web_search_definition(word_upper)
            if web_def and not _AW_DISALLOWED_PROPER_NOUN_REGEX.search(web_def):
                raw = web_def
            else:
                return None
        else:
            return None

    # Strip any leading (noun) or stray [inflections: ...] from raw and deduplicate
    raw = re.sub(r'\s*\[inflections:[^\]]*\]', '', raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r'^\s*\(noun\)\s*', '', raw.strip(), flags=re.IGNORECASE)
    raw = deduplicate_repeated_text(raw)

    # Comprehensive pointer pattern: matches "plural of X", "diminutive of X", "synonym of X", "of or pertaining to X", etc.
    # Note: (?!\s+[a-zA-Z0-9]) ensures X is a standalone word and not part of a multi-word phrase like "mean girl"
    pointer_pattern = re.compile(
        r'(?i)\b((?:'
        r'(?:plural|present participle|past participle|simple past|past tense|past|'
        r'third-person singular simple present indicative|third-person singular present|third-person singular|'
        r'conjugation|gerund|alternative form|alternative spelling|alternative letter-case form|variant form|variant spelling|variant|'
        r'diminutive|diminutive form|synonym|synonym for|comparative form|comparative|superlative form|superlative|'
        r'female equivalent|feminine form|masculine form|agent noun|frequentative|verbal noun|spelling)\s+(?:of|for)|'
        r'(?:of\s+or\s+)?(?:pertaining|relating)\s+to'
        r')\s+(?:a\s+|an\s+|the\s+)?)\b([a-zA-Z\-]+)\b(?!\s+[a-zA-Z0-9])',
        re.DOTALL
    )

    m = pointer_pattern.search(raw)
    if m:
        target_raw = m.group(2)
        target = target_raw.upper()
        # If the pointer is already followed by a parenthetical definition, it is already resolved!
        after_target = raw[m.end(2):].lstrip()
        m_trailing_paren = re.match(r'^(?:\[[a-z]+[^\]]*\]\s*)?\((.+)\)$', after_target, re.IGNORECASE)
        already_has_paren = after_target.startswith('(') or bool(m_trailing_paren)
        if not already_has_paren:
            is_case_pointer = 'alternative letter-case form' in m.group(1).lower()
            target_resolved = None
            if target != word_upper:
                target_resolved = format_resolved_definition(target, visited.copy(), allow_online=allow_online)
            if not target_resolved and target != word_upper:
                target_resolved = get_definition_cached_or_online(target, allow_online=allow_online) or lookup_wiki_definition_from_db(target)
            if not target_resolved and target_raw != word_upper:
                target_resolved = get_definition_cached_or_online(target_raw, allow_online=allow_online)
            if not target_resolved and target == word_upper and allow_online:
                # Target is same word in different casing (e.g. Malayophobia vs malayophobia)
                target_resolved = lookup_raw_definition_online(target_raw)
            if target_resolved:
                target_clean = re.sub(r'^\s*\(noun\)\s*', '', target_resolved.strip(), flags=re.IGNORECASE)
                target_clean = re.sub(r'\s*\[inflections:[^\]]*\]', '', target_clean, flags=re.IGNORECASE).strip()
                if is_case_pointer:
                    raw = target_clean
                else:
                    target_clean_cmp = target_clean.rstrip(".").strip()
                    target_core = re.sub(r'^\s*\([^)]*\)\s*', '', target_clean).strip()
                    target_core = re.sub(r'\s*\[[a-z]+[^\]]*\]\s*$', '', target_core).strip().rstrip('.').strip()
                    already_in_raw = (
                        (target_core and len(target_core) >= 5 and target_core.lower() in raw.lower()) or
                        (target_clean_cmp and target_clean_cmp.lower() in raw.lower()) or
                        f"({target_clean_cmp})" in raw or f"({target_clean})" in raw
                    )
                    if not already_in_raw:
                        end_idx = m.end(2)
                        raw = raw[:end_idx] + f" ({target_clean})" + raw[end_idx:]

    raw = deduplicate_repeated_text(raw)

    # Check if raw starts with leading parenthesis (e.g. (verb) meaning, (hawaiian) meaning)
    # Preserve exact casing of domain/regional tags (e.g. (East Africa, chiefly Kenya), (motor racing))
    m = re.match(r'^\s*\(([^)]+)\)\s*(.*)', raw, re.IGNORECASE)
    if m:
        pos_raw = m.group(1).strip()
        meaning = m.group(2).strip()
        if pos_raw.lower() == 'noun':
            res = deduplicate_repeated_text(meaning)
        else:
            res = deduplicate_repeated_text(f"({pos_raw}) {meaning}")
        if res:
            DEFINITIONS_CACHE[word_upper] = res
        return res

    # Convert legacy format to clean format (no leading '(noun)')
    meaning, pos = clean_def_text(raw)
    pos_map = {
        'n': 'noun',
        'v': 'verb',
        'adj': 'adjective',
        'adv': 'adverb',
        'interj': 'interjection',
        'pron': 'pronoun',
        'prep': 'preposition',
        'conj': 'conjunction'
    }
    pos_full = pos_map.get(pos, pos)
    if pos_full == 'noun':
        res = deduplicate_repeated_text(meaning)
    else:
        res = deduplicate_repeated_text(f"({pos_full}) {meaning}")
    if res:
        DEFINITIONS_CACHE[word_upper] = res
    return res

_AW_INFLECTIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'aw_inflections.txt')
_AW_INFLECTIONS_CACHE = {}
_AW_INFLECTIONS_LOADED = False
_AW_INFLECTIONS_LOCK = threading.Lock()

def load_aw_inflections_cache():
    global _AW_INFLECTIONS_CACHE, _AW_INFLECTIONS_LOADED
    if _AW_INFLECTIONS_LOADED:
        return
    with _AW_INFLECTIONS_LOCK:
        if _AW_INFLECTIONS_LOADED:
            return
        if os.path.exists(_AW_INFLECTIONS_FILE):
            try:
                with open(_AW_INFLECTIONS_FILE, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if not line or ':' not in line:
                            continue
                        w, infs_str = line.split(':', 1)
                        w = w.strip().upper()
                        infs_str = infs_str.strip()
                        if not infs_str or infs_str.lower() == 'none':
                            _AW_INFLECTIONS_CACHE[w] = []
                        else:
                            _AW_INFLECTIONS_CACHE[w] = [x.strip().upper() for x in infs_str.split(',') if x.strip() and x.strip().upper() != w]
            except Exception as e:
                print(f"[AWInflections] Error loading cache file: {e}")
        _AW_INFLECTIONS_LOADED = True

def save_aw_inflection_to_disk(w, infs):
    try:
        with _AW_INFLECTIONS_LOCK:
            with open(_AW_INFLECTIONS_FILE, 'a', encoding='utf-8') as f:
                f.write(f"{w}:{','.join(infs) if infs else 'none'}\n")
    except Exception:
        pass

def is_word_in_any_dict(w):
    if not w:
        return False
    w_upper = w.upper().strip()
    return (
        w_upper in getattr(word_validator, 'nwl_words', set())
        or w_upper in getattr(word_validator, 'csw_words', set())
        or w_upper in getattr(word_validator, 'added_words', set())
        or w_upper in getattr(word_validator, 'long_words', set())
    )

_RE_INF_HEAD = re.compile(r'^(?:\([^)]+\)\s*)*([A-Z]{2,}),\s+')
_RE_INF_ROOT = re.compile(
    r'\b(?:plural|singular|(?:singular\s+or\s+)?attributive\s+form|conjugation|participle|past tense|simple past|past|gerund|'
    r'diminutive|comparative|superlative|inflection|indicative(?:\s+form)?|simple present|present tense|third-person singular(?:\s+present)?|'
    r'(?:comparative|superlative|inflected)\s+(?:form|spelling))\s+of\s+(?:a\s+|an\s+|the\s+)?([a-zA-Z\-]+)',
    re.I
)
_RE_ALT_FORM = re.compile(
    r'\b(?:alternative|obsolete|archaic|dated|variant|pronunciation|nonstandard|standard|eye dialect)\s+(?:form|spelling)\s+of\s+(?:a\s+|an\s+|the\s+)?([a-zA-Z\-]+)',
    re.I
)
_RE_NON_ALPHA = re.compile(r'[^A-Z]')
_RE_ADJ_BRACK = re.compile(r'\[adj(?:\s+[^\]]*)?\]\s*$', re.I)
_RE_ADJ_PREFIX = re.compile(
    r'^(?:\([^)]+\)\s*)*(?:of,?\s+(?:or\s+)?(?:relating|pertaining)\s+to|pertaining\s+to|relating\s+to|having\s+|characterized\s+by\s+|resembling\s+)',
    re.I
)
_RE_BRACK_INF = re.compile(r'\[([a-z]+)\s+([^\]]+)\]', re.I)
_RE_TOK_SPLIT = re.compile(r'[,/]|(?:\s+or\s+)|\s+')
_RE_STRIP_INFLECTIONS = re.compile(r'\s*\[inflections:[^\]]*\]', re.I)

def extract_root_from_definition(defn, self_word=None):
    if not defn:
        return None
    sw = self_word.upper().strip() if self_word else None
    m_head = _RE_INF_HEAD.match(defn)
    if m_head:
        r = m_head.group(1).upper()
        if r != sw:
            return r
    if ' of ' not in defn and ' OF ' not in defn:
        return None
    for m_inf in _RE_INF_ROOT.finditer(defn):
        r = _RE_NON_ALPHA.sub('', m_inf.group(1).upper())
        if r and r != sw:
            return r
    return None

def extract_alt_form_from_definition(defn, self_word=None):
    if not defn or (' of ' not in defn and ' OF ' not in defn):
        return None
    sw = self_word.upper().strip() if self_word else None
    for m_alt in _RE_ALT_FORM.finditer(defn):
        r = _RE_NON_ALPHA.sub('', m_alt.group(1).upper())
        if r and r != sw:
            return r
    return None

def _is_pure_adjective_def(d):
    if not d:
        return False
    dl = d.strip().lower()
    if dl.startswith('(adjective)') and '; (noun)' not in dl and '; (verb)' not in dl:
        return True
    if _RE_ADJ_BRACK.search(dl):
        return True
    if _RE_ADJ_PREFIX.match(dl):
        return True
    return False

def _core_def_for_inflection(d):
    if not d:
        return ''
    s = re.sub(r'\[[^\]]*\]', '', d)
    s = re.sub(r'^\s*\([^)]*\)\s*', '', s)
    return s.strip().rstrip('.').strip().lower()

def extract_bracket_inflections(defn, root):
    if not defn or '[' not in defn:
        return set()
    infs = set()
    root = root.upper()
    for m in _RE_BRACK_INF.finditer(defn):
        if m.group(1).lower() == 'inflections':
            continue
        content = m.group(2).strip()
        tokens = _RE_TOK_SPLIT.split(content)
        for tok in tokens:
            tok = tok.strip().upper()
            if not tok:
                continue
            if tok.startswith('-'):
                suf = tok[1:]
                if root.endswith('E') and suf.startswith(('E', 'I')):
                    infs.add(root[:-1] + suf)
                elif root.endswith('Y') and len(root) >= 2 and root[-2] not in 'AEIOU':
                    if suf in ('S', 'ES', 'IES'):
                        infs.add(root[:-1] + 'IES')
                    elif suf in ('ED', 'D', 'IED'):
                        infs.add(root[:-1] + 'IED')
                    elif suf in ('ER', 'R', 'IER'):
                        infs.add(root[:-1] + 'IER')
                    elif suf in ('EST', 'ST', 'IEST'):
                        infs.add(root[:-1] + 'IEST')
                    else:
                        infs.add(root + suf)
                else:
                    infs.add(root + suf)
            elif tok.isalpha() and len(tok) >= 2:
                infs.add(tok)
    infs.discard(root)
    return infs

def is_verified_inflection(w, cand, def_w=None, def_cand=None):
    w = w.upper().strip()
    cand = cand.upper().strip()
    if not w or not cand or w == cand:
        return False
    
    global DEFINITIONS_CACHE
    if def_w is None:
        def_w = DEFINITIONS_CACHE.get(w, '') if DEFINITIONS_CACHE else ''
    if def_cand is None:
        def_cand = DEFINITIONS_CACHE.get(cand, '') if DEFINITIONS_CACHE else ''
    if def_w and '[inflections:' in def_w.lower():
        def_w = re.sub(r'\s*\[inflections:[^\]]*\]', '', def_w, flags=re.IGNORECASE).strip()
    if def_cand and '[inflections:' in def_cand.lower():
        def_cand = re.sub(r'\s*\[inflections:[^\]]*\]', '', def_cand, flags=re.IGNORECASE).strip()
    
    # 1. def(cand) explicitly states root is w (e.g. 'plural of adenia', 'ADENIA, ...')
    root_c = extract_root_from_definition(def_cand, cand)
    if root_c and root_c == w:
        return True
        
    # 2. def(w) explicitly states root is cand (e.g. 'plural of adenia' when w is ADENIAS and cand is ADENIA)
    root_w = extract_root_from_definition(def_w, w)
    if root_w and root_w == cand:
        return True

    # 2.5 Both def(w) and def(cand) explicitly share the same root (sibling inflections)
    if root_w and root_c and root_w == root_c:
        return True
        
    # 3. def(w) has bracket notation explicitly listing cand (e.g. 'MEDIUM [n MEDIA]', 'WALK [v -ED, -ING, -S]')
    brack_w = extract_bracket_inflections(def_w, w)
    if cand in brack_w:
        return True
        
    # 4. def(cand) has bracket notation explicitly listing w
    brack_c = extract_bracket_inflections(def_cand, cand)
    if w in brack_c:
        return True
        
    # 4.5 Wiktionary verification: only query DB if root_c or root_w was not already extracted from DEFINITIONS_CACHE
    wiki_c = None
    root_c_wiki = None
    if not root_c:
        wiki_c = lookup_wiki_definition_from_db(cand)
        root_c_wiki = extract_root_from_definition(wiki_c, cand) if wiki_c else None
        if root_c_wiki:
            if root_c_wiki == w:
                return True
            if root_w and root_c_wiki == root_w:
                return True

    wiki_w = None
    root_w_wiki = None
    if not root_w:
        wiki_w = lookup_wiki_definition_from_db(w)
        root_w_wiki = extract_root_from_definition(wiki_w, w) if wiki_w else None
        if root_w_wiki:
            if root_w_wiki == cand:
                return True
            if root_c and root_w_wiki == root_c:
                return True
            if root_c_wiki and root_w_wiki == root_c_wiki:
                return True

    eff_root_w = root_w or root_w_wiki
    eff_root_c = root_c or root_c_wiki

    # 4.6 Alternative-spelling bridge ONLY when w and cand are morphological inflections (e.g. APPIE -> alt of APPY, APPIES -> plural of APPY)
    if is_plural_or_inflection(w, cand):
        alt_w = extract_alt_form_from_definition(def_w, w) or (extract_alt_form_from_definition(wiki_w, w) if wiki_w else None)
        alt_c = extract_alt_form_from_definition(def_cand, cand) or (extract_alt_form_from_definition(wiki_c, cand) if wiki_c else None)
        if alt_w and eff_root_c and alt_w == eff_root_c:
            return True
        if alt_c and eff_root_w and alt_c == eff_root_w:
            return True

    # 5. If either word explicitly identifies a different grammatical root, reject
    if eff_root_c and eff_root_c != w and eff_root_c != eff_root_w:
        return False
    if eff_root_w and eff_root_w != cand and eff_root_w != eff_root_c:
        return False

    # 5.5 Morphological disambiguation for -IES <-> -Y / -IE when neither word has a conflicting root pointer
    a, b = (w, cand) if len(w) <= len(cand) else (cand, w)
    def_a, def_b = (def_w, def_cand) if len(w) <= len(cand) else (def_cand, def_w)
    if b.endswith('IES') and len(b) > 4:
        if a.endswith('Y') and b == a[:-1] + 'IES':
            if not _is_pure_adjective_def(def_a) and not is_word_in_any_dict(b[:-1]):
                return True
        elif a.endswith('IE') and b == a + 'S':
            y_form = a[:-2] + 'Y'
            if not is_word_in_any_dict(y_form) or _is_pure_adjective_def(DEFINITIONS_CACHE.get(y_form, '') if DEFINITIONS_CACHE else ''):
                return True

    # 5.6 If both have identical non-empty core definitions and are grammatical inflections
    if def_w and def_cand and is_plural_or_inflection(w, cand):
        cw = _core_def_for_inflection(def_w)
        cc = _core_def_for_inflection(def_cand)
        if cw and len(cw) >= 10 and cw == cc:
            return True

    if def_cand:
        return False
        
    # 6. If def_cand is unindexed in DEFINITIONS_CACHE, allow ONLY if it is a regular grammatical inflection
    if is_plural_or_inflection(w, cand):
        return True
        
    return False

def get_candidates_from_root(root):
    r = root.upper()
    cands = {r + 'S', r + 'ES', r + 'ED', r + 'ING', r + 'ER', r + 'EST'}
    if r.endswith('E'):
        cands.add(r + 'D')
        if not r.endswith('IE'):
            cands.update({r + 'R', r + 'ST', r[:-1] + 'ING', r[:-1] + 'ED', r[:-1] + 'ER', r[:-1] + 'EST'})
    if r.endswith('Y'):
        cands.update({r[:-1] + 'IES', r[:-1] + 'IED', r[:-1] + 'IER', r[:-1] + 'IEST'})
    if r.endswith('IE'):
        cands.add(r[:-2] + 'YING')
    if len(r) >= 3 and r[-1] not in 'AEIOU':
        c = r[-1]
        cands.update({r + c + 'ED', r + c + 'ING', r + c + 'ER', r + c + 'EST'})
    return cands

def get_roots_for_word(w, defn, all_words=None):
    roots = set()
    r = extract_root_from_definition(defn, w)
    if not r:
        wiki_w = lookup_wiki_definition_from_db(w)
        if wiki_w:
            r = extract_root_from_definition(wiki_w, w)
    if r and r != w and (r in all_words if all_words is not None else is_word_in_any_dict(r)):
        roots.add(r)

    cands = []
    if w.endswith('IES') and len(w) > 3: cands.append(w[:-3] + 'Y')
    if w.endswith('ES') and len(w) > 3: cands.extend([w[:-2], w[:-1], w[:-2] + 'IS'])
    if w.endswith('S') and len(w) > 2 and not w.endswith(('SS', 'US', 'IS', 'AS')): cands.append(w[:-1])
    if w.endswith('ING') and len(w) > 4:
        cands.extend([w[:-3], w[:-3] + 'E'])
        if len(w) > 5 and w[-4] == w[-5]: cands.append(w[:-4])
        if w.endswith('YING'): cands.append(w[:-4] + 'IE')
    if w.endswith('ED') and len(w) > 3:
        cands.extend([w[:-2], w[:-1]])
        if w.endswith('IED'): cands.append(w[:-3] + 'Y')
        if len(w) > 4 and w[-3] == w[-4]: cands.append(w[:-3])
    if w.endswith('ER') and len(w) > 3:
        cands.extend([w[:-2], w[:-1]])
        if w.endswith('IER'): cands.append(w[:-3] + 'Y')
        if len(w) > 5 and w[-3] == w[-4]: cands.append(w[:-3])
    if w.endswith('EST') and len(w) > 4:
        cands.extend([w[:-3], w[:-2]])
        if w.endswith('IEST'): cands.append(w[:-4] + 'Y')
        if len(w) > 6 and w[-4] == w[-5]: cands.append(w[:-4])
    if w.endswith('I') and len(w) > 3: cands.append(w[:-1] + 'US')
    if w.endswith('AE') and len(w) > 3: cands.append(w[:-1])
    if w.endswith('ICES') and len(w) > 5: cands.extend([w[:-4] + 'EX', w[:-4] + 'IX'])

    global DEFINITIONS_CACHE
    for c in cands:
        if c != w and (c in all_words if all_words is not None else is_word_in_any_dict(c)):
            def_c = DEFINITIONS_CACHE.get(c, '') if DEFINITIONS_CACHE else ''
            if is_verified_inflection(w, c, defn, def_c):
                roots.add(c)
    return roots

def get_valid_inflections_for_aw_word(w):
    global _AW_INFLECTIONS_CACHE, DEFINITIONS_CACHE
    load_aw_inflections_cache()
    w = w.upper().strip()
    if w in _AW_INFLECTIONS_CACHE:
        return [x for x in _AW_INFLECTIONS_CACHE[w] if x != w]
    
    defn = DEFINITIONS_CACHE.get(w, '') if DEFINITIONS_CACHE else ''
    roots = get_roots_for_word(w, defn)
    candidates = set()
    candidates.update(get_candidates_from_root(w))
    for r in roots:
        if r != w:
            candidates.add(r)
            candidates.update(get_candidates_from_root(r))
    
    valid = []
    for cand in candidates:
        if cand != w and is_word_in_any_dict(cand):
            def_cand = DEFINITIONS_CACHE.get(cand, '') if DEFINITIONS_CACHE else ''
            if is_verified_inflection(w, cand, defn, def_cand):
                valid.append(cand)
            elif roots:
                for r in roots:
                    def_r = DEFINITIONS_CACHE.get(r, '') if DEFINITIONS_CACHE else ''
                    if is_verified_inflection(r, cand, def_r, def_cand):
                        valid.append(cand)
                        break
    
    valid = sorted(x for x in set(valid) if x != w)
    _AW_INFLECTIONS_CACHE[w] = valid
    save_aw_inflection_to_disk(w, valid)
    return valid

def append_aw_inflections_to_definition(w, defn):
    if not defn:
        return defn
    w_clean = w.upper().strip()
    if '[inflections:' in defn.lower():
        defn = re.sub(r'\s*\[inflections:[^\]]*\]', '', defn, flags=re.IGNORECASE).strip()
    infs = [x for x in get_valid_inflections_for_aw_word(w_clean) if x != w_clean]
    if not infs:
        return defn
    return f"{defn.rstrip()} [inflections: {', '.join(infs)}]"

def lookup_word_definition_and_pronunciation(word, allow_online=True):
    global DEFINITIONS_CACHE, PRONUNCIATIONS_CACHE
    if not DEFINITIONS_CACHE:
        load_definitions()
    if PRONUNCIATIONS_CACHE is None:
        load_pronunciations()

    word_upper = word.upper().strip()
    if word_validator and not getattr(word_validator, 'use_offensive_words', False):
        if word_upper in getattr(word_validator, 'offensive_words', set()):
            return None, None

    pronunciation = PRONUNCIATIONS_CACHE.get(word_upper)
    
    definition = format_resolved_definition(word_upper, allow_online=allow_online)
    if word_upper in getattr(word_validator, 'added_words', set()):
        definition = append_aw_inflections_to_definition(word_upper, definition)
    
    return definition, pronunciation

def ensure_definitions_for_words(words_list):
    global DEFINITIONS_PATH, DEFINITIONS_CACHE
    if not DEFINITIONS_PATH:
        DEFINITIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dictionaries', 'Definitions.txt')
    
    if not DEFINITIONS_CACHE:
        load_definitions()
        
    try:
        new_entries = []
        for w in words_list:
            w_upper = w.upper().strip()
            if not w_upper:
                continue

            current_def = DEFINITIONS_CACHE.get(w_upper, '')
            # Needs resolution if missing OR is an unresolved pointer (e.g. "plural of X" without root definition)
            needs_resolution = (
                not current_def 
                or bool(re.search(r'\b(?:plural|conjugation|participle|past tense|past|gerund|diminutive)\s+of\b', current_def, re.I) and '(' not in current_def)
            )

            if needs_resolution:
                formatted_def = format_resolved_definition(w_upper)
                if formatted_def:
                    DEFINITIONS_CACHE[w_upper] = formatted_def
                    new_entries.append((w_upper, formatted_def))
                    if w_upper in getattr(word_validator, 'added_words', set()):
                        get_valid_inflections_for_aw_word(w_upper)
                    
        if new_entries:
            with _DEFS_FILE_LOCK:
                with open(DEFINITIONS_PATH, 'a', encoding='utf-8') as f:
                    for w_upper, formatted_def in new_entries:
                        f.write(f"{w_upper} - {formatted_def}\n")
            print(f"[DefinitionsManager] Successfully appended definitions for {len(new_entries)} words.")
    except Exception as e:
        print(f"[DefinitionsManager] Error auto-saving definitions: {e}")

def ensure_definitions_background(words_list):
    import threading
    t = threading.Thread(target=ensure_definitions_for_words, args=(words_list,))
    t.daemon = True
    t.start()

_AW_DEFS_LOCK = threading.Lock()

def save_aw_definitions_batch(word_def_pairs):
    """Save resolved AW definitions to DB (wiktionary_definitions), wikdefs.txt, wikdefs_duplicate.txt, and Definitions.txt."""
    if not word_def_pairs:
        return
    global DEFINITIONS_CACHE
    base_dir = os.path.dirname(os.path.abspath(__file__))
    wikdefs_path = os.path.join(base_dir, 'dictionaries', 'wikdefs.txt')
    wikdefs_dup_path = os.path.join(base_dir, 'dictionaries', 'wikdefs_duplicate.txt')
    defs_path = os.path.join(base_dir, 'dictionaries', 'Definitions.txt')
    
    # 1. Update in-memory cache
    for w, d in word_def_pairs:
        DEFINITIONS_CACHE[w] = d
        
    # 2. Insert into morpheme.db (wiktionary_definitions table)
    try:
        conn = sqlite3.connect(DB_PATH, timeout=10)
        with conn:
            conn.executemany("INSERT OR REPLACE INTO wiktionary_definitions (word, definition) VALUES (?, ?);", word_def_pairs)
        conn.close()
    except Exception as db_err:
        print(f"[AWDefinitions] Error saving to DB: {db_err}")
        
    # 3. Append to wikdefs.txt and wikdefs_duplicate.txt
    try:
        with _AW_DEFS_LOCK:
            for p in [wikdefs_path, wikdefs_dup_path]:
                if os.path.exists(p):
                    with open(p, 'a', encoding='utf-8') as f:
                        for w, d in word_def_pairs:
                            f.write(f"{w}\t{d}\n")
        print(f"[AWDefinitions] Successfully saved {len(word_def_pairs)} definition(s) to DB and wikdefs files.")
    except Exception as io_err:
        print(f"[AWDefinitions] Error writing to wikdefs file: {io_err}")

    # 4. Append to Definitions.txt
    if os.path.exists(defs_path):
        try:
            with _DEFS_FILE_LOCK:
                with open(defs_path, 'a', encoding='utf-8') as f:
                    for w, d in word_def_pairs:
                        f.write(f"{w} - {d}\n")
            print(f"[AWDefinitions] Successfully appended {len(word_def_pairs)} definition(s) to Definitions.txt.")
        except Exception as def_err:
            print(f"[AWDefinitions] Error writing to Definitions.txt: {def_err}")

def ensure_aw_definitions_for_words(words_list):
    """
    Synchronously resolves authentic definitions for newly added words in Added Words (AW)
    and immediately writes them to wiktionary_definitions DB, wikdefs.txt,
    wikdefs_duplicate.txt, and Definitions.txt.
    Adheres strictly to AGENTS.md rules.
    """
    global DEFINITIONS_CACHE
    if not DEFINITIONS_CACHE:
        load_definitions()
        
    # Shorter/base words resolved first so inflections/plurals can reference them
    sorted_words = sorted(words_list, key=len)
    resolved_pairs = []
    
    def _is_unresolved_pointer(defn):
        if not defn:
            return False
        if _is_foreign_grammar_stub(defn):
            return True
        m = re.search(r'\b(?:plural|conjugation|participle|past tense|past|gerund|diminutive|alternative form|alternative spelling|variant)\s+(?:of|for)\s+(?:a\s+|an\s+|the\s+)?([a-zA-Z\-]+)', defn, re.I)
        if m:
            after_target = defn[m.end(1):].lstrip()
            if not after_target.startswith('('):
                return True
        return False

    def _clean_root_for_pointer(root_def):
        if not root_def:
            return ""
        clean = _RE_STRIP_INFLECTIONS.sub('', root_def.strip())
        clean = re.sub(r'^\s*Meaning Definition:\s*[A-Za-z0-9\-]+\s*(?:\([^)]*\)\s*)?(?:refers to|is)\s+', '', clean, flags=re.I)
        clean = re.sub(r'^\s*\((?:noun|verb|adjective|adverb|pronoun|preposition|conjunction|interjection)\)\s*', '', clean, flags=re.I).strip()
        clean = re.sub(r'^\s*\[[^\]]+\]\s*', '', clean).strip()
        if clean:
            clean = clean[0].upper() + clean[1:]
        return clean

    for w in sorted_words:
        w_upper = w.upper().strip()
        if not w_upper:
            continue
            
        current_def = DEFINITIONS_CACHE.get(w_upper)
        if not current_def:
            current_def = lookup_wiki_definition_from_db(w_upper)
        if current_def and ("custom word added" in current_def.lower() or "no definition available" in current_def.lower()):
            current_def = None
            
        needs_resolution = (
            not current_def 
            or _is_unresolved_pointer(current_def)
        )
        
        formatted_def = None
        if needs_resolution:
            # 1. Suffix rules adhering strictly to AGENTS.md (Plurals -IES, -ES, -S, Verb conjugations -ING, -ED, -ERS)
            # Evaluated FIRST so regular inflections inherit root definitions before external search/guesses
            # Plurals (-IES, -ES, -S)
            if w_upper.endswith('IES') and len(w_upper) > 4:
                r_ie = w_upper[:-1]
                r_y = w_upper[:-3] + 'Y'
                def_ie = DEFINITIONS_CACHE.get(r_ie) or lookup_wiki_definition_from_db(r_ie) or format_resolved_definition(r_ie)
                def_y = DEFINITIONS_CACHE.get(r_y) or lookup_wiki_definition_from_db(r_y) or format_resolved_definition(r_y)
                chosen_root, chosen_def = None, None
                if def_ie and (not def_y or _is_pure_adjective_def(def_y)):
                    chosen_root, chosen_def = r_ie, def_ie
                elif def_y:
                    chosen_root, chosen_def = r_y, def_y
                elif def_ie:
                    chosen_root, chosen_def = r_ie, def_ie
                if chosen_root and chosen_def:
                    clean_root = _clean_root_for_pointer(chosen_def)
                    formatted_def = f"plural of {chosen_root.lower()} ({clean_root})"
            if not formatted_def and w_upper.endswith('ES') and len(w_upper) > 4:
                for cand in [w_upper[:-2], w_upper[:-1], w_upper[:-2] + 'IS']:
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"plural of {cand.lower()} ({clean_root})"
                        break
            elif w_upper.endswith('S') and not w_upper.endswith(('SS', 'US', 'IS', 'AS')) and len(w_upper) > 3:
                cand = w_upper[:-1]
                root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                if root_def:
                    clean_root = _clean_root_for_pointer(root_def)
                    formatted_def = f"plural of {cand.lower()} ({clean_root})"
            elif w_upper.endswith('I') and len(w_upper) > 3 and not w_upper.endswith('AI'):
                # -I -> -US (e.g. LOCHI -> LOCHUS, CACTI -> CACTUS, ALUMNI -> ALUMNUS, FUNGI -> FUNGUS, SYLLABI -> SYLLABUS)
                cand = w_upper[:-1] + 'US'
                root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                if root_def:
                    clean_root = _clean_root_for_pointer(root_def)
                    formatted_def = f"plural of {cand.lower()} ({clean_root})"
            elif w_upper.endswith('AE') and len(w_upper) > 3:
                # -AE -> -A (e.g. LARVAE -> LARVA, ALGAE -> ALGA, NEBULAE -> NEBULA)
                cand = w_upper[:-1]
                root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                if root_def:
                    clean_root = _clean_root_for_pointer(root_def)
                    formatted_def = f"plural of {cand.lower()} ({clean_root})"
            elif w_upper.endswith('A') and len(w_upper) > 4:
                # -A -> -UM or -ON (e.g. STRATA -> STRATUM, BACTERIA -> BACTERIUM, CRITERIA -> CRITERION)
                for cand in [w_upper[:-1] + 'UM', w_upper[:-1] + 'ON']:
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"plural of {cand.lower()} ({clean_root})"
                        break
            elif w_upper.endswith('ICES') and len(w_upper) > 5:
                # -ICES -> -EX or -IX (e.g. VERTICES -> VERTEX, MATRICES -> MATRIX, INDICES -> INDEX)
                for cand in [w_upper[:-4] + 'EX', w_upper[:-4] + 'IX']:
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"plural of {cand.lower()} ({clean_root})"
                        break
                
            # Verb conjugations (-ING, -ED)
            if not formatted_def:
                if w_upper.endswith('ING') and len(w_upper) > 5:
                    for cand in [w_upper[:-3], w_upper[:-3] + 'E']:
                        root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                        if root_def:
                            clean_root = _clean_root_for_pointer(root_def)
                            formatted_def = f"(verb) present participle and gerund of {cand.lower()} ({clean_root})"
                            break
                elif w_upper.endswith('ED') and len(w_upper) > 4:
                    for cand in [w_upper[:-2], w_upper[:-1]]:
                        root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                        if root_def:
                            clean_root = _clean_root_for_pointer(root_def)
                            formatted_def = f"(verb) simple past and past participle of {cand.lower()} ({clean_root})"
                            break

            # Agent nouns (-ERS, -ER)
            if not formatted_def:
                if w_upper.endswith('ERS') and len(w_upper) > 4:
                    cand = w_upper[:-1]
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"plural of {cand.lower()} ({clean_root})"
                elif w_upper.endswith('ER') and len(w_upper) > 3:
                    for cand in [w_upper[:-2], w_upper[:-1]]:
                        root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                        if root_def:
                            clean_root = _clean_root_for_pointer(root_def)
                            formatted_def = f"(noun) One who, or that which, {cand.lower()}s ({clean_root})."
                            break

            # -NESS and -LY derivations
            if not formatted_def:
                if w_upper.endswith('NESS') and len(w_upper) > 5:
                    cand = w_upper[:-4]
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"The quality, state, or condition of being {cand.lower()} ({clean_root})"
                elif w_upper.endswith('LY') and len(w_upper) > 4:
                    cand = w_upper[:-2]
                    root_def = DEFINITIONS_CACHE.get(cand) or lookup_wiki_definition_from_db(cand) or format_resolved_definition(cand)
                    if root_def:
                        clean_root = _clean_root_for_pointer(root_def)
                        formatted_def = f"(adverb) In a {cand.lower()} manner ({clean_root})"

            # 2. Standard resolution via Wiktionary API & pointer resolution
            if not formatted_def:
                formatted_def = format_resolved_definition(w_upper)

            # 3. Check _AW_CHECK_DEF_CACHE from validation phase
            if not formatted_def:
                cached_defs = _AW_CHECK_DEF_CACHE.get(w_upper)
                if cached_defs:
                    for cd in cached_defs:
                        if cd and "custom word added" not in cd.lower():
                            if _is_unresolved_pointer(cd):
                                resolved_cd = format_resolved_definition(w_upper)
                                if resolved_cd and not _is_unresolved_pointer(resolved_cd):
                                    formatted_def = resolved_cd
                                    break
                            formatted_def = cd
                            break

            # 4. Check get_word_definitions_for_aw_check
            if not formatted_def:
                chk_defs = get_word_definitions_for_aw_check(w_upper, allow_online=True)
                if chk_defs:
                    for cd in chk_defs:
                        if cd and "custom word added" not in cd.lower():
                            if _is_unresolved_pointer(cd):
                                resolved_cd = format_resolved_definition(w_upper)
                                if resolved_cd and not _is_unresolved_pointer(resolved_cd):
                                    formatted_def = resolved_cd
                                    break
                            formatted_def = cd
                            break

            # 5. Prefix decomposition rules (DIS-, DE-, UN-, RE-, MIS-, OVER-, OUT-, PRE-, POST-, NON-, SUB-, INTER-)
            if not formatted_def:
                prefixes = [
                    ('DIS', 'To remove, reverse, or deprive of', 'The absence, opposite, or removal of', 'un'),
                    ('DE', 'To remove, reduce, or reverse', 'The reduction or removal of', 'un'),
                    ('UN', 'To reverse or undo', 'Not', 'un'),
                    ('RE', 'To repeat or do again', 'A second or repeated', 're'),
                    ('MIS', 'To do incorrectly, improperly, or badly', 'Incorrect or improper', 'mis'),
                    ('OVER', 'To do to excess or exceed', 'Excessive', 'over'),
                    ('OUT', 'To surpass, exceed, or outdo in', 'Outward', 'out'),
                    ('PRE', 'To do beforehand or in advance', 'Prior or previous', 'pre'),
                    ('POST', 'To do after or subsequent to', 'Subsequent or later', 'post'),
                    ('NON', 'Not to', 'The absence or lack of', 'non'),
                    ('SUB', 'To subordinate or place under', 'Subordinate, secondary, or lower', 'sub'),
                    ('INTER', 'To connect, link, or place between', 'Occurring between or among', 'inter'),
                ]
                for pref, v_template, n_template, alt_prefix in prefixes:
                    if w_upper.startswith(pref) and len(w_upper) > len(pref) + 2:
                        root = w_upper[len(pref):]
                        root_def = DEFINITIONS_CACHE.get(root) or lookup_wiki_definition_from_db(root) or format_resolved_definition(root)
                        if root_def:
                            clean_root = re.sub(r'\[[^\]]+\]', '', root_def).strip()
                            clean_root = re.sub(r'^\s*\(noun\)\s*', '', clean_root, flags=re.I)
                            clean_root = re.sub(r'^\s*\(verb\)\s*', '', clean_root, flags=re.I)
                            is_verb = '[v' in root_def or 'to ' in root_def.lower() or root_def.startswith('(verb)')
                            if is_verb:
                                formatted_def = f"(verb) {v_template} {root.lower()} ({clean_root}); to {alt_prefix}{root.lower()}."
                            else:
                                formatted_def = f"(noun) {n_template} {root.lower()} ({clean_root})."
                            break

            # 6. Fallback lexicographical definition based on web search & AI judgment
            if not formatted_def:
                web_def = lookup_web_search_definition(w_upper)
                if web_def:
                    formatted_def = web_def
                # Do not synthesize generic tautological placeholders; leave undefined if no real definition is found.
        else:
            formatted_def = current_def

        if formatted_def and _is_unresolved_pointer(formatted_def):
            # 1. Try format_resolved_definition
            resolved_ptr = format_resolved_definition(w_upper)
            if resolved_ptr and not _is_unresolved_pointer(resolved_ptr):
                formatted_def = resolved_ptr
            else:
                # 2. Extract target word and look up definition directly
                m_t = re.search(r'\b(?:plural|conjugation|participle|past tense|past|gerund|diminutive|alternative form|alternative spelling|variant)\s+(?:of|for)\s+(?:a\s+|an\s+|the\s+)?([a-zA-Z\-]+)', formatted_def, re.I)
                if m_t:
                    target_w = m_t.group(1).upper()
                    target_d = DEFINITIONS_CACHE.get(target_w) or lookup_wiki_definition_from_db(target_w) or format_resolved_definition(target_w)
                    if target_d:
                        clean_t = _clean_root_for_pointer(target_d)
                        if clean_t:
                            formatted_def = f"{formatted_def.strip()} ({clean_t})"

        if formatted_def:
            resolved_pairs.append((w_upper, formatted_def))
            DEFINITIONS_CACHE[w_upper] = formatted_def
            
    if resolved_pairs:
        save_aw_definitions_batch(resolved_pairs)
        global _AW_INFLECTIONS_CACHE
        _AW_INFLECTIONS_CACHE.clear()

def lookup_definition_image(word):
    image_url = None
    word_lower = word.lower()
    for ext in ['png', 'jpg', 'jpeg', 'webp']:
        img_path = os.path.join(os.path.dirname(__file__), 'static', 'images', 'definitions', f"{word_lower}.{ext}")
        if os.path.exists(img_path):
            image_url = f"/static/images/definitions/{word_lower}.{ext}"
            break
    return image_url

# ---------------------------------------------------------------------------
# WIKIPEDIA COMMON NOUN RESOLUTION & PROPER NOUN FILTER
# Guarantees that Wikipedia articles referenced in Morpheme explain a common noun
# meaning of the word rather than a proper noun (e.g. books, cities, bands, people).
# ---------------------------------------------------------------------------
WIKI_COMMON_NOUN_OVERRIDES = {
    'ECHITES': ('Echites', 'https://en.wikipedia.org/wiki/Echites'),
    'ECHITESES': ('Echites', 'https://en.wikipedia.org/wiki/Echites'),
    'RAMPION': ('Rampion', 'https://en.wikipedia.org/wiki/Campanula_rapunculus'),
    'RAMPIONS': ('Rampion', 'https://en.wikipedia.org/wiki/Campanula_rapunculus'),
    'ANDESYTE': ('Andesite', 'https://en.wikipedia.org/wiki/Andesite'),
    'ANDESYTES': ('Andesite', 'https://en.wikipedia.org/wiki/Andesite'),
    'ANDESITE': ('Andesite', 'https://en.wikipedia.org/wiki/Andesite'),
    'ANDESITES': ('Andesite', 'https://en.wikipedia.org/wiki/Andesite'),
    'CORSELET': ('Corslet', 'https://en.wikipedia.org/wiki/Corslet'),
    'CORSELETS': ('Corslet', 'https://en.wikipedia.org/wiki/Corslet'),
    'CORSLET': ('Corslet', 'https://en.wikipedia.org/wiki/Corslet'),
    'CORSLETS': ('Corslet', 'https://en.wikipedia.org/wiki/Corslet'),
    'FRIGATEBIRD': ('Frigatebird', 'https://en.wikipedia.org/wiki/Frigatebird'),
    'FRIGATEBIRDS': ('Frigatebird', 'https://en.wikipedia.org/wiki/Frigatebird'),
    'MESITE': ('Mesite', 'https://en.wikipedia.org/wiki/Mesite'),
    'MESITES': ('Mesite', 'https://en.wikipedia.org/wiki/Mesite'),
    'PAICHE': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'PAICHES': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'ARAPAIMA': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'ARAPAIMAS': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'PIRARUCU': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'PIRARUCUS': ('Arapaima', 'https://en.wikipedia.org/wiki/Arapaima'),
    'CALYPSO': ('Calypso music', 'https://en.wikipedia.org/wiki/Calypso_music'),
    'COGENER': ('Congener (chemistry)', 'https://en.wikipedia.org/wiki/Congener_(chemistry)'),
    'COGENERS': ('Congener (chemistry)', 'https://en.wikipedia.org/wiki/Congener_(chemistry)'),
    'CONGENER': ('Congener (chemistry)', 'https://en.wikipedia.org/wiki/Congener_(chemistry)'),
    'CONGENERS': ('Congener (chemistry)', 'https://en.wikipedia.org/wiki/Congener_(chemistry)'),
    'FARADAY': ('Faraday constant', 'https://en.wikipedia.org/wiki/Faraday_constant'),
    'TURKEY': ('Turkey (bird)', 'https://en.wikipedia.org/wiki/Turkey_(bird)'),
    'COLT': ('Colt (horse)', 'https://en.wikipedia.org/wiki/Colt_(horse)'),
    'CARDIGAN': ('Cardigan (sweater)', 'https://en.wikipedia.org/wiki/Cardigan_(sweater)'),
    'CHEVRON': ('Chevron (insignia)', 'https://en.wikipedia.org/wiki/Chevron_(insignia)'),
    'FORD': ('Ford (crossing)', 'https://en.wikipedia.org/wiki/Ford_(crossing)'),
    'CHINA': ('Porcelain', 'https://en.wikipedia.org/wiki/Porcelain'),
    'PANAMA': ('Panama hat', 'https://en.wikipedia.org/wiki/Panama_hat'),
    'JORDAN': ('Chamber pot', 'https://en.wikipedia.org/wiki/Chamber_pot'),
    'MERCURY': ('Mercury (element)', 'https://en.wikipedia.org/wiki/Mercury_(element)'),
    'NEWTON': ('Newton (unit)', 'https://en.wikipedia.org/wiki/Newton_(unit)'),
    'PASCAL': ('Pascal (unit)', 'https://en.wikipedia.org/wiki/Pascal_(unit)'),
    'TESLA': ('Tesla (unit)', 'https://en.wikipedia.org/wiki/Tesla_(unit)'),
    'HENRY': ('Henry (unit)', 'https://en.wikipedia.org/wiki/Henry_(unit)'),
    'WEBER': ('Weber (unit)', 'https://en.wikipedia.org/wiki/Weber_(unit)'),
    'SIEMENS': ('Siemens (unit)', 'https://en.wikipedia.org/wiki/Siemens_(unit)'),
    'GRAY': ('Gray (unit)', 'https://en.wikipedia.org/wiki/Gray_(unit)'),
    'CURIE': ('Curie (unit)', 'https://en.wikipedia.org/wiki/Curie_(unit)'),
    'POISE': ('Poise (unit)', 'https://en.wikipedia.org/wiki/Poise_(unit)'),
    'STOKES': ('Stokes (unit)', 'https://en.wikipedia.org/wiki/Stokes_(unit)'),
    'GAUSS': ('Gauss (unit)', 'https://en.wikipedia.org/wiki/Gauss_(unit)'),
    'MAXWELL': ('Maxwell (unit)', 'https://en.wikipedia.org/wiki/Maxwell_(unit)'),
    'GILBERT': ('Gilbert (unit)', 'https://en.wikipedia.org/wiki/Gilbert_(unit)'),
    'BAR': ('Bar (unit)', 'https://en.wikipedia.org/wiki/Bar_(unit)'),
    'ROOK': ('Rook (chess)', 'https://en.wikipedia.org/wiki/Rook_(chess)'),
    'PAWN': ('Pawn (chess)', 'https://en.wikipedia.org/wiki/Pawn_(chess)'),
    'BENEDICT': ('Eggs Benedict', 'https://en.wikipedia.org/wiki/Eggs_Benedict'),
    'CAESAR': ('Caesar salad', 'https://en.wikipedia.org/wiki/Caesar_salad'),
    'ALEXANDER': ('Alexander (cocktail)', 'https://en.wikipedia.org/wiki/Alexander_(cocktail)'),
    'ACER': ('Acer (plant)', 'https://en.wikipedia.org/wiki/Acer_(plant)'),
    'ACERS': ('Acer (plant)', 'https://en.wikipedia.org/wiki/Acer_(plant)'),
    'AMOLE': ('Chlorogalum', 'https://en.wikipedia.org/wiki/Chlorogalum'),
    'AMOLES': ('Chlorogalum', 'https://en.wikipedia.org/wiki/Chlorogalum'),
    'CAINITO': ('Chrysophyllum cainito', 'https://en.wikipedia.org/wiki/Chrysophyllum_cainito'),
    'CAINITOS': ('Chrysophyllum cainito', 'https://en.wikipedia.org/wiki/Chrysophyllum_cainito'),
    # Words with NO common noun Wikipedia article (proper nouns only):
    'SAMMO': (None, None),
    'SAMMOS': (None, None),
    'VINELAND': (None, None),
    'BETHESDA': (None, None),
}

_PROPER_NOUN_INDICATORS = [
    'novel by', 'book by', 'film directed by', 'movie directed by', 'album by',
    'song by', 'band', 'rock band', 'musical group', 'singer', 'musician',
    'actor', 'actress', 'politician', 'chemist and physicist', 'physicist',
    'english chemist', 'born ', 'died ', 'american writer', 'author',
    'martial artist', 'choreographer', 'filmmaker', 'film director', 'film producer',
    'screenwriter', 'stuntman', 'stunt performer', 'athlete', 'footballer',
    'baseball player', 'basketball player', 'wrestler', 'professional wrestler',
    'cricketer', 'tennis player', 'golfer',
    'city in', 'town in', 'village in', 'municipality in', 'county in',
    'capital of', 'country in', 'island in', 'river in', 'mountain in',
    'unincorporated community', 'census-designated place', 'commune in',
    'company', 'corporation', 'brand of', 'subsidiary of', 'video game',
    'given name', 'surname', 'family name', 'human settlement',
    'ancient greek', 'greek mythology', 'roman mythology', 'biblical',
    'pool in jerusalem', 'new testament',
    'church in', 'chapel in', 'cathedral in', 'parish in',
    'area of coastal', 'historical region', 'region in', 'historic site'
]

_WIKI_RESOLVED_CACHE = {}

def _init_wiki_common_noun_cache():
    global _WIKI_RESOLVED_CACHE
    try:
        with sqlite3.connect(DB_PATH, timeout=10) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS wiki_common_noun_cache (
                    word TEXT PRIMARY KEY,
                    is_common_noun INTEGER,
                    wiki_url TEXT,
                    wiki_title TEXT
                );
            ''')
            # Prune any stale false entries so common nouns are never improperly suppressed
            conn.execute('DELETE FROM wiki_common_noun_cache WHERE is_common_noun = 0')
            conn.commit()
            rows = conn.execute('SELECT word, is_common_noun, wiki_url, wiki_title FROM wiki_common_noun_cache WHERE is_common_noun = 1').fetchall()
            for w, is_cn, u, t in rows:
                if u and t:
                    _WIKI_RESOLVED_CACHE[w.upper()] = (True, u, t)
    except Exception as e:
        print(f"[WikiCache] Warning initializing cache from DB: {e}")

_init_wiki_common_noun_cache()

def save_wiki_cache(w_upper, is_cn, u, t):
    _WIKI_RESOLVED_CACHE[w_upper] = (bool(is_cn), u, t)
    try:
        with sqlite3.connect(DB_PATH, timeout=5) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO wiki_common_noun_cache (word, is_common_noun, wiki_url, wiki_title)
                VALUES (?, ?, ?, ?)
            ''', (w_upper, 1 if is_cn else 0, u, t))
    except Exception:
        pass

def is_proper_noun(desc, extract):
    if not desc and not extract:
        return False
    d = (desc or '').lower()
    e = (extract or '')[:300].lower()
    return any(ind in d or ind in e for ind in _PROPER_NOUN_INDICATORS)

def resolve_wiki_common_noun(word: str, definition: str = '', lemma: str = None):
    """
    Resolve Wikipedia URL and title for a confirmed common noun with zero network latency.
    Runs in <0.01ms entirely in memory, avoiding server blocking during batch lookups.
    """
    if not word:
        return False, None, None
    w_upper = word.strip().upper()

    # 1. Check explicit overrides first
    if w_upper in WIKI_COMMON_NOUN_OVERRIDES:
        t, u = WIKI_COMMON_NOUN_OVERRIDES[w_upper]
        if not t or not u:
            return False, None, None
        return True, u, t

    # 2. Check cached resolution
    if w_upper in _WIKI_RESOLVED_CACHE:
        is_cn, u, t = _WIKI_RESOLVED_CACHE[w_upper]
        if is_cn and u:
            return True, u, t

    # 3. Resolve canonical title and URL from lemma
    base = (lemma.strip() if lemma else word.strip().lower())
    title = base.capitalize()

    # Contextual parenthetical overrides based on definition clues
    def_lower = (definition or '').lower()
    if any(k in def_lower for k in ('bird', 'fowl', 'gallinaceous', 'fregata', 'mesitornithidae')) and title in ('Turkey', 'Frigatebird'):
        title = f"{title} (bird)"
    elif any(k in def_lower for k in ('horse', 'foal', 'stallion', 'equine')) and title in ('Colt', 'Mustang'):
        title = f"{title} (horse)"
    elif any(k in def_lower for k in ('electricity', 'coulomb', 'unit', 'physics', 'measure', 'charge')) and title in ('Newton', 'Pascal', 'Tesla', 'Henry', 'Weber', 'Siemens', 'Curie', 'Poise', 'Stokes', 'Gauss', 'Maxwell', 'Gilbert', 'Bar'):
        title = f"{title} (unit)"
    elif any(k in def_lower for k in ('sweater', 'garment', 'clothing', 'jacket', 'coat', 'fabric', 'dress')) and title in ('Cardigan',):
        title = f"{title} (sweater)"
    elif any(k in def_lower for k in ('insignia', 'badge', 'stripe', 'chevron')) and title in ('Chevron',):
        title = f"{title} (insignia)"
    elif any(k in def_lower for k in ('river', 'shallow', 'crossing', 'water')) and title in ('Ford',):
        title = f"{title} (crossing)"
    elif any(k in def_lower for k in ('hat', 'cap', 'headwear')) and title in ('Panama',):
        title = f"{title} hat"
    elif any(k in def_lower for k in ('same kind', 'same nature', 'related chemical', 'congener', 'substance', 'nature')) and title in ('Congener', 'Cogener'):
        title = "Congener (chemistry)"
    elif any(k in def_lower for k in ('chess', 'game piece', 'board game')) and title in ('Rook', 'Pawn'):
        title = f"{title} (chess)"

    import urllib.parse
    ret_url = f'https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}'
    save_wiki_cache(w_upper, True, ret_url, title)
    return True, ret_url, title

_NOUN_DEF_REGEX = re.compile(
    r'(?:'
    r'\[(?:[a-z\s,/]*\b)?n(?:oun)?\b|'
    r'^\s*\((?:noun|proper\s+noun|n\.)\)|'
    r'\[inflections:\s+[a-z\-]+s\b|'
    r'\b(?:plural|agent noun|diminutive)\s+(?:of|for)\b|'
    r'\b(?:plural\s+form|noun)\b|'
    r'\b(?:someone|anyone|a\s+person|one|those|people)\s+who\b|'
    r'\b(?:citizen|inhabitant|native|member|resident|ruler|leader|official|follower|supporter|advocate|practitioner)\s+of\b|'
    r'\b(?:(?:an?|any|each|every|one|all|(?:any|one|each)\s+of\s+(?:several|five|four|three|two|[0-9]+)?)\s+(?:[a-z\-]+\s+)*(?:type|kind|species|genus|family|order|breed|variety|group|member|class)\s+of)\b|'
    r'\b(?:(?:an?|any|each|one)\s+(?:[a-z\-]+\s+)*(?:enzyme|protein|hormone|chemical|substance|compound|mineral|metal|alloy|element|acid|alkaloid|polymer|lipid|sugar|vitamin|organism|plant|animal|tree|shrub|flower|bird|waterbird|seabird|songbird|fish|insect|beetle|reptile|mammal|crustacean|mollusk|device|instrument|tool|apparatus|machine|vessel|vehicle|garment|clothing|fabric|structure|building|settlement|town|city|region|shield|armor|armour|weapon|sword|blade|dagger|helm|helmet|buckler|breastplate|rock|stone|gem|gemstone|fruit|berry|nut|vegetable|produce|seed|fungus|mushroom|herb|vine|crop|root))\b|'
    r'\b(?:in\s+the\s+(?:genus|family|order|class)\s+[A-Z][a-z]+)\b|'
    r'\b(?:synonym|another name|alternative name)\s+of\b|'
    r'\b(?:the\s+)?(?:act|action|process|practice|state|condition|quality|property|study|science|art|doctrine|theory|belief|system)\s+of\b'
    r')',
    re.IGNORECASE
)

_EXPLICIT_NON_NOUN_REGEX = re.compile(
    r'(?:'
    r'\[(?:adv|adj|v|prep|conj|interj|pron)\b|'
    r'^\s*\((?:adjective|adverb|verb|transitive\s+verb|intransitive\s+verb|preposition|conjunction|interjection|pronoun)\b'
    r')',
    re.IGNORECASE
)

_EXPLICIT_NOUN_TAG_REGEX = re.compile(
    r'(?:'
    r'\[(?:[a-z\s,/]*\b)?n(?:oun)?\b|'
    r'^\s*\((?:noun|proper\s+noun|n\.)\)'
    r')',
    re.IGNORECASE
)

_NOUN_SUFFIX_REGEX = re.compile(
    r'(?:tion|sion|ment|ness|ity|ism|ship|hood|ist|ance|ence)s?$',
    re.IGNORECASE
)

_CROSS_REF_POINTER_REGEX = re.compile(
    r'\b(?:'
    r'(?:archaic|alternative|alternate|obsolete|variant|historical|dialectal|anglicised|anglicized|british|american|us|uk|rare|former|chiefly\s+[a-z]+)?\s*'
    r'(?:spelling|form|variant)\s+(?:of|for)|'
    r'spelling\s+variant\s+of|'
    r'plural\s+(?:of|for)|'
    r'singular\s+(?:of|for)|'
    r'diminutive\s+(?:of|for)|'
    r'variant\s+of|'
    r'same\s+as|'
    r'synonym\s+of|'
    r'another\s+name\s+for|'
    r'also\s+(?:called|known\s+as|spelled)|'
    r'aka\b|a\.k\.a\.\b|'
    r'also|'
    r'see\s+(?:also\s+)?'
    r')\s+(?:the\s+|a\s+|an\s+)?([A-Za-z\-]+(?:\s+[A-Za-z\-]+)?)',
    re.IGNORECASE
)

_IS_NOUN_WIKI_CACHE = {}

def check_is_noun_and_get_wiki(word: str, definition: str):
    """
    Check if a word is a noun, and if so, return (is_noun, wiki_url, wiki_title).
    Ultra-fast (<0.1ms) local calculation with zero external network latency.
    """
    if not word:
        return False, None, None
    raw = word.strip()
    w_upper = raw.upper()
    if w_upper in _IS_NOUN_WIKI_CACHE:
        return _IS_NOUN_WIKI_CACHE[w_upper]
    w_lower = raw.lower()
    d = definition or ''

    # Fast path: check explicit overrides upfront
    if w_upper in WIKI_COMMON_NOUN_OVERRIDES:
        t, u = WIKI_COMMON_NOUN_OVERRIDES[w_upper]
        if not t or not u:
            res = (False, None, None)
        else:
            res = (True, u, t)
        if len(_IS_NOUN_WIKI_CACHE) >= 50000:
            _IS_NOUN_WIKI_CACHE.clear()
        _IS_NOUN_WIKI_CACHE[w_upper] = res
        return res

    global DEFINITIONS_CACHE
    raw_def = DEFINITIONS_CACHE.get(w_upper, '') if isinstance(DEFINITIONS_CACHE, dict) else ''
    combined_text = f"{d} {raw_def}".strip()

    ref_target = None
    m_ptr = _CROSS_REF_POINTER_REGEX.search(combined_text)
    if m_ptr:
        candidate_ref = m_ptr.group(1).lower().strip('-')
        if candidate_ref != w_lower and len(candidate_ref) > 2:
            ref_target = candidate_ref

    if not ref_target and raw_def:
        m_root = re.match(r'^([A-Za-z\-]+),\s*(.*)', raw_def)
        if m_root:
            cand_root = m_root.group(1).lower().strip('-')
            if cand_root != w_lower and len(cand_root) > 2:
                ref_target = cand_root

    # Definition head pattern: e.g. "An arapaima, also called the pirarucu..."
    if not ref_target:
        m_head = re.match(r'^(?:an?|the)\s+([A-Za-z\-]+)(?:,|\s+also|\s+aka|\s+called|\s+\()', combined_text, re.IGNORECASE)
        if m_head:
            cand_head = m_head.group(1).lower().strip('-')
            if cand_head != w_lower and len(cand_head) > 2:
                ref_target = cand_head

    # If ref_target is in WIKI_COMMON_NOUN_OVERRIDES, return its target
    if ref_target and ref_target.upper() in WIKI_COMMON_NOUN_OVERRIDES:
        t, u = WIKI_COMMON_NOUN_OVERRIDES[ref_target.upper()]
        if t and u:
            return True, u, t

    # Follow chained variants up to 3 hops (e.g. A is variant of B, B is spelling of C -> C)
    if ref_target and isinstance(DEFINITIONS_CACHE, dict):
        curr_ref = ref_target
        hops = 0
        while curr_ref and hops < 3:
            hops += 1
            ref_def = DEFINITIONS_CACHE.get(curr_ref.upper(), '')
            if not ref_def:
                break
            m_next = _CROSS_REF_POINTER_REGEX.search(ref_def)
            if m_next:
                next_cand = m_next.group(1).lower().strip('-')
                if next_cand and next_cand != curr_ref and len(next_cand) > 2:
                    curr_ref = next_cand
                    continue
            break
        if curr_ref:
            ref_target = curr_ref

    if ref_target and isinstance(DEFINITIONS_CACHE, dict):
        ref_raw_def = DEFINITIONS_CACHE.get(ref_target.upper(), '')
        if ref_raw_def:
            combined_text = f"{combined_text} {ref_raw_def}".strip()

    has_explicit_non_noun = bool(_EXPLICIT_NON_NOUN_REGEX.search(combined_text))
    has_explicit_noun_tag = bool(_EXPLICIT_NOUN_TAG_REGEX.search(combined_text))

    is_noun = False
    try:
        from nltk.corpus import wordnet as wn
        wn_direct = wn.synsets(w_lower)
        wn_direct_nouns = wn.synsets(w_lower, pos=wn.NOUN)
        wn_ref_nouns = wn.synsets(ref_target, pos=wn.NOUN) if ref_target else []
        wn_ref_all = wn.synsets(ref_target) if ref_target else []

        # 1. WordNet Authority: if WordNet knows the word or its reference target
        if wn_direct:
            if wn_direct_nouns:
                is_noun = True
            elif wn_ref_nouns:
                is_noun = True
            else:
                # WordNet indexes this word, and it has ZERO noun senses (e.g. VEHEMENT, DIALYSE, DESTROY, QUICKLY)
                return False, None, None
        elif ref_target and wn_ref_all:
            if wn_ref_nouns:
                is_noun = True
            else:
                return False, None, None
    except Exception:
        pass

    if not is_noun:
        # If definition explicitly tags as non-noun and not noun (e.g. (verb), (adjective))
        if has_explicit_non_noun and not has_explicit_noun_tag:
            return False, None, None

        # 2. Check semantic noun patterns in definition (e.g. citizen of, digestive enzyme, plural of)
        if _NOUN_DEF_REGEX.search(combined_text):
            is_noun = True
        else:
            try:
                from nltk.corpus import wordnet as wn
                m = wn.morphy(w_lower, wn.NOUN)
                if m and wn.synsets(m, pos=wn.NOUN):
                    is_noun = True
                elif ref_target and wn.synsets(ref_target, pos=wn.NOUN):
                    is_noun = True
                elif not has_explicit_non_noun and _NOUN_SUFFIX_REGEX.search(w_lower):
                    is_noun = True
            except Exception:
                if not has_explicit_non_noun and _NOUN_SUFFIX_REGEX.search(w_lower):
                    is_noun = True

    # 3. Symmetrical noun check between singular and plural forms
    if not is_noun and isinstance(DEFINITIONS_CACHE, dict):
        if w_lower.endswith('s') and not w_lower.endswith('ss'):
            sing_cand = w_lower[:-1]
            sing_def = DEFINITIONS_CACHE.get(sing_cand.upper(), '')
            if sing_def and (_NOUN_DEF_REGEX.search(sing_def) or _EXPLICIT_NOUN_TAG_REGEX.search(sing_def)):
                is_noun = True
        else:
            plur_cand = w_lower + 's'
            plur_def = DEFINITIONS_CACHE.get(plur_cand.upper(), '')
            if plur_def and ('plural of' in plur_def.lower() or _EXPLICIT_NOUN_TAG_REGEX.search(plur_def)):
                is_noun = True

    if not is_noun:
        res = (False, None, None)
        if len(_IS_NOUN_WIKI_CACHE) >= 50000:
            _IS_NOUN_WIKI_CACHE.clear()
        _IS_NOUN_WIKI_CACHE[w_upper] = res
        return res

    lemma = None
    # If the word itself is an established noun in WordNet, prefer its base lemma over archaic pointers
    try:
        from nltk.corpus import wordnet as wn
        m = wn.morphy(w_lower, wn.NOUN)
        if m:
            lemma = m
    except Exception:
        pass

    # 1. Variants and alternative spellings directly target the canonical main word
    if not lemma and ref_target:
        lemma = ref_target

    if not lemma and raw_def:
        m_root = re.match(r'^([A-Za-z\-]+),\s*(.*)', raw_def)
        if m_root:
            root_word = m_root.group(1).lower().strip('-')
            if root_word != w_lower and len(root_word) > 2:
                lemma = root_word

    if not lemma:
        m_plural = re.search(r'\b(?:plural|diminutive)\s+(?:of|for)\s+([A-Za-z\-]+)', combined_text, re.IGNORECASE)
        if m_plural:
            cand_p = m_plural.group(1).lower().strip('-')
            if cand_p != w_lower and len(cand_p) > 2:
                lemma = cand_p

    if not lemma:
        is_plural_def = bool(re.search(r'\b(?:plural|diminutive)\s+(?:of|for|form)\b', combined_text, re.IGNORECASE))
        if is_plural_def:
            try:
                from nltk.corpus import wordnet as wn
                m = wn.morphy(w_lower, wn.NOUN)
                if m and m != w_lower:
                    lemma = m
            except Exception:
                pass

        if not lemma and is_plural_def:
            cand = None
            if w_lower.endswith('ies') and len(w_lower) > 4:
                cand = w_lower[:-3] + 'y'
            elif w_lower.endswith(('ses', 'xes', 'zes', 'ches', 'shes')) and len(w_lower) > 4:
                cand = w_lower[:-2]
            elif w_lower.endswith('s') and not w_lower.endswith('ss') and len(w_lower) > 3:
                cand = w_lower[:-1]
            if cand and isinstance(DEFINITIONS_CACHE, dict) and cand.upper() in DEFINITIONS_CACHE:
                lemma = cand

    if not lemma:
        lemma = w_lower

    title = lemma.capitalize()
    res = resolve_wiki_common_noun(word, combined_text, lemma)
    if len(_IS_NOUN_WIKI_CACHE) >= 50000:
        _IS_NOUN_WIKI_CACHE.clear()
    _IS_NOUN_WIKI_CACHE[w_upper] = res
    return res

_WORD_DICTS_CACHE = {}

def get_word_dictionaries(word: str) -> list:
    """Returns the list of dictionaries the word belongs to: NWL, CSW, AW."""
    if not word:
        return []
    w_upper = word.strip().upper()
    if word_validator and not getattr(word_validator, 'use_offensive_words', False):
        if w_upper in getattr(word_validator, 'offensive_words', set()):
            return []
    if w_upper in _WORD_DICTS_CACHE:
        return _WORD_DICTS_CACHE[w_upper]
    word_validator.ensure_csw_loaded()
    in_nwl = w_upper in getattr(word_validator, 'nwl_words', set()) or w_upper in getattr(word_validator, 'long_words', set())
    in_csw = w_upper in getattr(word_validator, 'csw_words', set()) or w_upper in getattr(word_validator, 'long_words', set())
    in_aw = w_upper in getattr(word_validator, 'added_words', set())
    if not in_nwl and 'NWL' in TOOLS_DICT_CACHE:
        in_nwl = w_upper in TOOLS_DICT_CACHE['NWL'].get('set', set())
    if not in_csw and 'CSW' in TOOLS_DICT_CACHE:
        in_csw = w_upper in TOOLS_DICT_CACHE['CSW'].get('set', set())
    res = []
    if in_nwl:
        res.append('NWL')
    if in_csw:
        res.append('CSW')
    if in_aw:
        res.append('AW')
    if len(_WORD_DICTS_CACHE) < 500000:
        _WORD_DICTS_CACHE[w_upper] = res
    return res

def is_word_in_new_lists(word: str) -> bool:
    """Returns True if the word is in any of the 'new' word lists (New NWL, New CSW, New AW)."""
    if not word:
        return False
    w_upper = word.strip().upper()
    if word_validator and not getattr(word_validator, 'use_offensive_words', False):
        if w_upper in getattr(word_validator, 'offensive_words', set()):
            return False
    all_new_dict = load_tools_dictionary('all_new')
    if all_new_dict and w_upper in all_new_dict.get('set', set()):
        return True
    return False

_DEF_RESPONSE_CACHE = {}

@app.route('/api/definition', methods=['GET'])
def get_definition():
    word = request.args.get('word', '').upper()
    if not word:
        return jsonify({'error': 'Word parameter required'}), 400

    if word_validator and not getattr(word_validator, 'use_offensive_words', False):
        if word in getattr(word_validator, 'offensive_words', set()):
            resp = jsonify({
                'word': word, 
                'definition': "No definition available for this word.",
                'pronunciation': None,
                'image_url': None,
                'division_info': {'count': 0, 'max_count': 0, 'division': 0, 'max_divisions': 0, 'division_str': 'None', 'points': 0, 'base_points': 0, 'max_points': 0},
                'is_noun': False,
                'wiki_url': None,
                'wiki_title': None,
                'lists': []
            })
            resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
            return resp

    cached_static = _DEF_RESPONSE_CACHE.get(word)
    if cached_static is not None:
        definition, pronunciation, image_url, is_noun, wiki_url, wiki_title, lists = cached_static
    else:
        definition, pronunciation = lookup_word_definition_and_pronunciation(word)
        image_url = lookup_definition_image(word)
        is_noun, wiki_url, wiki_title = check_is_noun_and_get_wiki(word, definition)
        lists = get_word_dictionaries(word)
        if len(_DEF_RESPONSE_CACHE) >= 20000:
            _DEF_RESPONSE_CACHE.clear()
        _DEF_RESPONSE_CACHE[word] = (definition, pronunciation, image_url, is_noun, wiki_url, wiki_title, lists)

    import tally_divisions as td
    div_info = td.get_word_division_info(word)

    resp = jsonify({
        'word': word, 
        'definition': definition or "No definition available for this word.",
        'pronunciation': pronunciation,
        'image_url': image_url,
        'division_info': div_info,
        'is_noun': is_noun,
        'wiki_url': wiki_url,
        'wiki_title': wiki_title,
        'lists': lists,
        'is_new': is_word_in_new_lists(word)
    })
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return resp

@app.route('/api/definitions/batch', methods=['POST'])
def get_definitions_batch():
    """Fast, non-blocking batch definition resolution for Subanagrams and in-room prefetching."""
    data = request.get_json(silent=True) or {}
    words = data.get('words') or []
    if not isinstance(words, list):
        return jsonify({'error': 'words must be a list'}), 400

    clean_words = []
    seen = set()
    for w in words[:100]:
        cw = str(w).strip().upper()
        if cw and cw not in seen:
            seen.add(cw)
            clean_words.append(cw)

    if not clean_words:
        return jsonify({'definitions': {}})

    import tally_divisions as td
    res = {}
    batch_start = time.time()
    for word in clean_words:
        # Time budget: never allow a batch call to block worker threads longer than 3.0s
        if time.time() - batch_start > 3.0:
            break
        defn, pron = lookup_word_definition_and_pronunciation(word, allow_online=False)
        img = lookup_definition_image(word)
        div_info = td.get_word_division_info(word)
        lists = get_word_dictionaries(word)
        is_noun, wiki_url, wiki_title = check_is_noun_and_get_wiki(word, defn)

        res[word] = {
            'word': word,
            'definition': defn or "No definition available for this word.",
            'pronunciation': pron,
            'image_url': img,
            'division_info': div_info,
            'is_noun': is_noun,
            'wiki_url': wiki_url,
            'wiki_title': wiki_title,
            'lists': lists,
            'is_new': is_word_in_new_lists(word)
        }
    resp = jsonify({'definitions': res})
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return resp

_WIKI_SUMMARY_CACHE = {}

@app.route('/api/wikipedia_summary', methods=['GET'])
def get_wikipedia_summary():
    """
    Fetch clean in-app Wikipedia summary/extract for words.
    Uses Wikipedia's official REST API, disambiguates to common noun articles,
    and filters out proper nouns (such as books, towns, bands, or persons).
    Caches responses to guarantee near-instant lookup with zero UI lag.
    """
    global _WIKI_SUMMARY_CACHE
    if len(_WIKI_SUMMARY_CACHE) > 10000:
        _WIKI_SUMMARY_CACHE.clear()
    title = request.args.get('title', '').strip()
    word = request.args.get('word', '').strip()
    if not title and not word:
        return jsonify({'error': 'Title or word parameter required'}), 400

    target_word = (word or title).strip().upper()
    cache_key = f"{title.lower()}|{target_word.lower()}"
    if cache_key in _WIKI_SUMMARY_CACHE:
        return jsonify(_WIKI_SUMMARY_CACHE[cache_key])

    import urllib.request, urllib.parse, json, re
    headers = {'User-Agent': 'MorphemeWordGame/1.0 (https://morpheme.games; contact@morpheme.games)'}

    # 1. Check if word is known to have NO common noun article on Wikipedia
    if target_word in WIKI_COMMON_NOUN_OVERRIDES and WIKI_COMMON_NOUN_OVERRIDES[target_word][0] is None:
        proper_only_res = {
            'title': title or target_word.capitalize(),
            'description': 'Proper Noun Filter',
            'extract': f'Wikipedia does not currently have an article explaining the noun meaning of this word. Available articles for "{title or target_word.capitalize()}" refer exclusively to proper nouns (such as works of fiction, geographic locations, or proper names).',
            'is_disambiguation': False,
            'is_proper_only': True,
            'bullets': [],
            'thumbnail': None,
            'url': None
        }
        _WIKI_SUMMARY_CACHE[cache_key] = proper_only_res
        return jsonify(proper_only_res)

    # 2. Check if an override gives a specific common noun article
    lookup_title = title
    override_slug = None
    if target_word in WIKI_COMMON_NOUN_OVERRIDES:
        ov_title, ov_url = WIKI_COMMON_NOUN_OVERRIDES[target_word]
        if ov_title:
            lookup_title = ov_title
        if ov_url and '/wiki/' in ov_url:
            override_slug = ov_url.split('/wiki/')[-1]

    def_text, _ = lookup_word_definition_and_pronunciation(target_word)
    def_lower = (def_text or '').lower()

    ref_cand = None
    m_ref = _CROSS_REF_POINTER_REGEX.search(def_text or '')
    if m_ref:
        candidate_ref = m_ref.group(1).lower().strip('-')
        if candidate_ref != target_word.lower() and len(candidate_ref) > 2:
            ref_cand = candidate_ref
    if not ref_cand:
        m_head = re.match(r'^(?:an?|the)\s+([A-Za-z\-]+)(?:,|\s+also|\s+aka|\s+called|\s+\()', def_text or '', re.IGNORECASE)
        if m_head:
            candidate_head = m_head.group(1).lower().strip('-')
            if candidate_head != target_word.lower() and len(candidate_head) > 2:
                ref_cand = candidate_head

    safe_title = override_slug if override_slug else urllib.parse.quote(lookup_title.replace(' ', '_'), safe='')
    result = {
        'title': lookup_title,
        'description': '',
        'extract': '',
        'is_disambiguation': False,
        'is_proper_only': False,
        'bullets': [],
        'thumbnail': None,
        'url': f"https://en.wikipedia.org/wiki/{safe_title}"
    }

    try:
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{safe_title}"
        req = urllib.request.Request(summary_url, headers=headers)
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            if override_slug and data.get('title') and lookup_title.lower() != data.get('title', '').lower():
                result['title'] = f"{lookup_title} ({data.get('title')})"
            else:
                result['title'] = data.get('title') or lookup_title
            result['description'] = data.get('description') or ''
            result['extract'] = data.get('extract') or ''
            result['url'] = data.get('content_urls', {}).get('desktop', {}).get('page') or result['url']
            if data.get('thumbnail'):
                result['thumbnail'] = data.get('thumbnail', {}).get('source')
            desc_l = (result['description'] or '').lower()
            if (data.get('type') == 'disambiguation' 
                or 'topics referred to' in desc_l 
                or 'index of plants' in desc_l 
                or 'set index' in desc_l 
                or 'list of plants with the same common name' in desc_l):
                result['is_disambiguation'] = True
    except Exception:
        # Fallback to ref_cand if safe_title 404s
        if ref_cand and ref_cand.lower() != lookup_title.lower() and len(ref_cand) > 2:
            try:
                cand_title = ref_cand.capitalize()
                fb_safe = urllib.parse.quote(cand_title.replace(' ', '_'), safe='')
                fb_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{fb_safe}"
                req = urllib.request.Request(fb_url, headers=headers)
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                    result['title'] = data.get('title') or cand_title
                    result['description'] = data.get('description') or ''
                    result['extract'] = data.get('extract') or ''
                    result['url'] = data.get('content_urls', {}).get('desktop', {}).get('page') or f"https://en.wikipedia.org/wiki/{fb_safe}"
                    if data.get('thumbnail'):
                        result['thumbnail'] = data.get('thumbnail', {}).get('source')
                    if data.get('type') == 'disambiguation' or (result['description'].lower() == 'topics referred to by the same term'):
                        result['is_disambiguation'] = True
                    lookup_title = result['title']
                    safe_title = fb_safe
            except Exception:
                pass

    # 3. Disambiguation bullet resolution: if result is a disambiguation page, resolve to matching topic bullet
    if result.get('is_disambiguation'):
        try:
            # Collect definitions for the target word, cross-references, and Wikipedia destination title
            app_defs = [def_text] if def_text else []
            if ref_cand:
                r_def, _ = lookup_word_definition_and_pronunciation(ref_cand.upper())
                if r_def and r_def not in app_defs:
                    app_defs.append(r_def)

            dest_head = (result.get('title') or '').split('(')[0].strip().upper()
            if dest_head and dest_head != target_word:
                h_def, _ = lookup_word_definition_and_pronunciation(dest_head)
                if h_def and h_def not in app_defs:
                    app_defs.append(h_def)

            parse_target = (result.get('title') or lookup_title).split('(')[0].strip()
            parse_safe = urllib.parse.quote(parse_target.replace(' ', '_'), safe='')
            parse_url = f"https://en.wikipedia.org/w/api.php?action=parse&page={parse_safe}&prop=text&redirects=1&format=json"
            p_req = urllib.request.Request(parse_url, headers=headers)
            with urllib.request.urlopen(p_req, timeout=3.5) as p_resp:
                p_data = json.loads(p_resp.read().decode('utf-8'))
                html = p_data.get('parse', {}).get('text', {}).get('*', '')
                if html:
                    items = re.findall(r'<li>(.*?)</li>', html, re.DOTALL)
                    stop_words = {'the', 'and', 'for', 'with', 'that', 'this', 'from', 'also', 'may', 'refer', 'term', 'something', 'refers', 'such', 'other', 'also'}
                    def_words = set()
                    for d in app_defs:
                        for w in re.findall(r'[a-zA-Z]{3,}', d.lower()):
                            if w not in stop_words:
                                def_words.add(w.rstrip('s'))

                    synonyms = set(def_words)
                    try:
                        from nltk.corpus import wordnet as wn
                        for w in def_words:
                            for s in wn.synsets(w):
                                for l in s.lemmas():
                                    cl = l.name().lower().replace('_', ' ')
                                    for sw in re.findall(r'[a-zA-Z]{3,}', cl):
                                        if sw not in stop_words:
                                            synonyms.add(sw.rstrip('s'))
                    except Exception:
                        pass

                    candidates = []
                    for item in items[:15]:
                        m_link = re.search(r'<a\s+href="/wiki/([^"#:]+)"', item)
                        if not m_link:
                            continue
                        cand_page = urllib.parse.unquote(m_link.group(1)).replace('_', ' ')
                        cand_text = re.sub(r'<[^>]+>', '', item).strip()
                        if is_proper_noun(None, cand_text):
                            continue

                        cand_safe = urllib.parse.quote(cand_page.replace(' ', '_'), safe='')
                        s_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{cand_safe}"
                        try:
                            s_req = urllib.request.Request(s_url, headers=headers)
                            with urllib.request.urlopen(s_req, timeout=3.0) as s_resp:
                                s_data = json.loads(s_resp.read().decode('utf-8'))
                        except Exception:
                            continue

                        if s_data.get('type') == 'disambiguation':
                            continue
                        if is_proper_noun(s_data.get('description'), s_data.get('extract')):
                            continue

                        s_title = s_data.get('title') or cand_page
                        s_desc = s_data.get('description') or ''
                        s_extract = s_data.get('extract') or ''

                        bullet_words = {w.rstrip('s') for w in re.findall(r'[a-zA-Z]{3,}', cand_text.lower()) if w not in stop_words}
                        summary_words = {w.rstrip('s') for w in re.findall(r'[a-zA-Z]{3,}', f"{s_desc} {s_extract}".lower()) if w not in stop_words}

                        d_matches = (def_words & bullet_words) | (def_words & summary_words)
                        s_matches = (synonyms & bullet_words) | (synonyms & summary_words)

                        score = len(d_matches) * 4 + len(s_matches) * 2

                        dest_root = parse_target.lower().rstrip('s')
                        if dest_root in s_title.lower():
                            score += 6
                        else:
                            score -= 10

                        if re.match(r'^[A-Z][a-z]+\s+[a-z]+$', s_title):
                            score -= 5

                        candidates.append({
                            'score': score,
                            'title': s_title,
                            'description': s_desc,
                            'extract': s_extract,
                            'url': s_data.get('content_urls', {}).get('desktop', {}).get('page') or f"https://en.wikipedia.org/wiki/{cand_safe}",
                            'thumbnail': s_data.get('thumbnail', {}).get('source') if s_data.get('thumbnail') else None
                        })

                    if candidates:
                        candidates.sort(key=lambda x: x['score'], reverse=True)
                        best = candidates[0]
                        if best['score'] > 0:
                            result['title'] = best['title']
                            result['description'] = best['description']
                            result['extract'] = best['extract']
                            result['url'] = best['url']
                            result['thumbnail'] = best['thumbnail']
                            result['is_disambiguation'] = False
                            result['is_proper_only'] = False
                            result['bullets'] = []
        except Exception:
            pass

    # 4. If the article is still a disambiguation page or a proper noun, attempt resolution to common noun
    is_prop = is_proper_noun(result.get('description'), result.get('extract'))
    if (result.get('is_disambiguation') or is_prop) and not result.get('is_proper_only'):
        is_cn, cn_url, cn_title = resolve_wiki_common_noun(target_word, def_text or '', lookup_title.lower())
        resolved_common_noun = False
        if is_cn and cn_title and cn_title.lower() != lookup_title.lower():
            try:
                cn_safe = urllib.parse.quote(cn_title.replace(' ', '_'), safe='')
                cn_url_fetch = f"https://en.wikipedia.org/api/rest_v1/page/summary/{cn_safe}"
                req = urllib.request.Request(cn_url_fetch, headers=headers)
                with urllib.request.urlopen(req, timeout=3.5) as cn_resp:
                    cn_data = json.loads(cn_resp.read().decode('utf-8'))
                    if not is_proper_noun(cn_data.get('description'), cn_data.get('extract')):
                        result['title'] = cn_data.get('title') or cn_title
                        result['description'] = cn_data.get('description') or ''
                        result['extract'] = cn_data.get('extract') or ''
                        result['url'] = cn_data.get('content_urls', {}).get('desktop', {}).get('page') or cn_url
                        result['thumbnail'] = cn_data.get('thumbnail', {}).get('source') if cn_data.get('thumbnail') else None
                        result['is_disambiguation'] = False
                        result['is_proper_only'] = False
                        resolved_common_noun = True
            except Exception:
                pass
        
        # If it was a proper noun and was not replaced by a confirmed common noun article:
        if is_prop and not resolved_common_noun:
            result['is_proper_only'] = True
            result['description'] = 'Proper Noun Filter'
            result['extract'] = f'Wikipedia does not currently have an article explaining the noun meaning of this word. Available articles for "{lookup_title}" refer exclusively to proper nouns (such as works of fiction, geographic locations, or proper names).'
            result['bullets'] = []
            result['thumbnail'] = None
            result['url'] = None

    if not result.get('is_proper_only') and (result.get('is_disambiguation') or not result.get('extract')):
        try:
            parse_url = f"https://en.wikipedia.org/w/api.php?action=parse&page={safe_title}&prop=text&mobileformat=1&format=json"
            p_req = urllib.request.Request(parse_url, headers=headers)
            with urllib.request.urlopen(p_req, timeout=3.5) as p_resp:
                p_data = json.loads(p_resp.read().decode('utf-8'))
                html = p_data.get('parse', {}).get('text', {}).get('*', '')
                if html:
                    items = re.findall(r'<li>(.*?)</li>', html, re.DOTALL)
                    bullets = []
                    for item in items[:12]:
                        txt = re.sub(r'<[^>]+>', '', item).strip()
                        if txt and len(txt) > 4:
                            bullets.append(txt)
                    if bullets:
                        result['bullets'] = bullets
                    if not result.get('extract'):
                        first_p = re.search(r'<p>(.*?)</p>', html, re.DOTALL)
                        if first_p:
                            p_txt = re.sub(r'<[^>]+>', '', first_p.group(1)).strip()
                            if p_txt:
                                result['extract'] = p_txt
        except Exception:
            pass

    _WIKI_SUMMARY_CACHE[cache_key] = result
    return jsonify(result)




# Initialize developer messages database
def init_contact_db():
    conn = sqlite3.connect('developer_messages.db')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT,
            email TEXT,
            message TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_contact_db()

@app.route('/api/contact', methods=['POST'])
def submit_contact():
    data = request.get_json()
    email = data.get('email')
    message = data.get('message')
    
    if not email or not message:
        return jsonify({'error': 'Email and message are required'}), 400
        
    user_id = session.get('user_id', 0)
    username = session.get('username', 'Guest')
    
    try:
        conn = sqlite3.connect('developer_messages.db')
        conn.execute('INSERT INTO messages (user_id, username, email, message) VALUES (?, ?, ?, ?)',
                    (user_id, username, email, message))
        conn.commit()
        conn.close()
        
        print(f"[Contact] Message from {username} ({email}): {message[:50]}...")
        return jsonify({'success': True, 'message': 'Message sent successfully!'})
    except Exception as e:
        print(f"[Contact] Error saving message: {e}")
        return jsonify({'error': 'Failed to send message'}), 500

# --- TOOLS ENDPOINTS ---
STARTUP_WARMUP_COMPLETE = False

@app.route('/api/startup/status', methods=['GET'])
def get_startup_status():
    global STARTUP_WARMUP_COMPLETE
    return jsonify({
        'warmed_up': STARTUP_WARMUP_COMPLETE,
        'csw_loaded': word_validator.csw_words is not None and len(word_validator.csw_words) > 0,
        'definitions_loaded': DEFINITIONS_CACHE is not None and len(DEFINITIONS_CACHE) > 0
    })

# ---------------------------------------------------------------------------
# NIGHTLY CLEANUP: Null out all_words_paths for rounds older than 90 days.
# This column stores tile-path coordinates for every valid word on a board
# (~10 KB per row on average). After 90 days nobody reviews old replays, so
# we shred just that one column while leaving all scores, words, WPM, etc.
# intact. Runs once immediately at startup, then repeats every 24 hours.
# ---------------------------------------------------------------------------
def _prune_old_word_paths():
    import time as _time
    while True:
        try:
            with get_db() as conn:
                result = conn.execute(
                    """UPDATE round_history
                          SET all_words_paths = NULL
                        WHERE all_words_paths IS NOT NULL
                          AND timestamp < datetime('now', '-90 days')"""
                )
                pruned = result.rowcount
            if pruned > 0:
                print(f"[Nightly Cleanup] Nulled all_words_paths on {pruned} round_history row(s) older than 90 days.")
            else:
                print("[Nightly Cleanup] all_words_paths pruning: nothing to clear today.")
        except Exception as _e:
            print(f"[Nightly Cleanup] Error pruning all_words_paths: {_e}")
        _time.sleep(86400)  # 24 hours

threading.Thread(target=_prune_old_word_paths, daemon=True).start()

# ---------------------------------------------------------------------------
# AUTOMATED RETENTION: Prune non-visible rounds from round_history
# USER MANDATE: Only keep information that is displaying somewhere throughout
# the app. When it falls out of use / visibility, get rid of it.
# ---------------------------------------------------------------------------
def prune_non_visible_round_history():
    """
    Identifies all rounds currently visible anywhere in the UI:
    - User Profile: 50 Recent Rounds per user
    - User Profile: 50 Exceptional Rounds per user (performance_ratio >= 2.0)
    - User Profile: Rounds producing Top 200 Best Words per user
    - Leaderboards / Records: Top 50 records (Scores, Words, PE, WPM)
    - Active Rooms: Recent rounds (last 48 hours)
    - Tournament rounds
    
    Before removing non-visible records, career totals are updated in users
    and user_ratings so user career stats (games, wins, total points) never decrease.
    """
    import json
    try:
        with get_db() as conn:
            c = conn.cursor()

            # Ensure total_points column exists on users
            try:
                c.execute('ALTER TABLE users ADD COLUMN total_points INTEGER DEFAULT 0;')
            except sqlite3.OperationalError:
                pass

            user_rows = c.execute('SELECT DISTINCT user_id FROM round_history WHERE user_id > 0').fetchall()
            user_ids = [r[0] for r in user_rows]

            # 1. Roll up lifetime stats into users before any pruning
            for uid in user_ids:
                rows = c.execute('''
                    SELECT id, total_score, timestamp, room_id, round_number, words_json, performance_ratio
                    FROM round_history
                    WHERE user_id = ?
                    ORDER BY timestamp DESC, id DESC
                ''', (uid,)).fetchall()
                if not rows:
                    continue

                tot_score = sum(r[1] for r in rows if r[1])
                # Only count multiplayer rounds where >= 2 players played for games_played
                multi_row = c.execute('''
                    SELECT COUNT(DISTINCT rh.id)
                    FROM round_history rh
                    WHERE rh.user_id = ?
                      AND EXISTS (
                          SELECT 1 FROM round_history rh2
                          WHERE rh2.room_id = rh.room_id
                            AND rh2.round_number = rh.round_number
                            AND rh2.user_id != rh.user_id
                            AND rh2.total_score > 0
                      )
                ''', (uid,)).fetchone()
                tot_games = multi_row[0] if (multi_row and multi_row[0] is not None) else 0
                c.execute('''
                    UPDATE users 
                    SET games_played = ?,
                        total_points = MAX(COALESCE(total_points, 0), ?)
                    WHERE id = ?
                ''', (tot_games, tot_score, uid))

            # 2. Identify all visible round IDs across the application
            visible_ids = set()

            # 2a. Recent 50 rounds per user
            for uid in user_ids:
                recents = c.execute('''
                    SELECT id FROM round_history 
                    WHERE user_id = ? 
                    ORDER BY timestamp DESC, id DESC 
                    LIMIT 50
                ''', (uid,)).fetchall()
                for r in recents:
                    visible_ids.add(r[0])

            # 2b. Exceptional 50 rounds per user
            for uid in user_ids:
                exceptions = c.execute('''
                    SELECT id FROM round_history 
                    WHERE user_id = ? AND performance_ratio >= 2.0
                    ORDER BY timestamp DESC, id DESC 
                    LIMIT 50
                ''', (uid,)).fetchall()
                for r in exceptions:
                    visible_ids.add(r[0])

            # 2c. Best Words (Top 200 per user)
            for uid in user_ids:
                u_rounds = c.execute('''
                    SELECT id, words_json, timestamp, total_score, board_format
                    FROM round_history 
                    WHERE user_id = ? 
                    ORDER BY timestamp DESC, id DESC
                ''', (uid,)).fetchall()

                user_words = []
                for r in u_rounds:
                    try:
                        words = json.loads(r[1]) if r[1] else []
                        for w in words:
                            if isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0):
                                continue
                            w_text = w.get('word', '').upper() if isinstance(w, dict) else str(w).upper()
                            if len(w_text) >= 7:
                                user_words.append({
                                    'round_id': r[0],
                                    'word': w_text,
                                    'points': w.get('points', 0) if isinstance(w, dict) else 0,
                                    'timestamp': r[2]
                                })
                    except Exception:
                        pass

                sorted_bw = sorted(user_words, key=lambda x: (x['timestamp'], x['points'], len(x['word'])), reverse=True)[:200]
                for w in sorted_bw:
                    visible_ids.add(w['round_id'])

            # 2d. Leaderboard Top 50 records across categories
            for r in c.execute('SELECT id FROM round_history ORDER BY total_score DESC LIMIT 50').fetchall():
                visible_ids.add(r[0])
            for r in c.execute('SELECT id FROM round_history WHERE best_word IS NOT NULL ORDER BY best_word_score DESC, LENGTH(best_word) DESC LIMIT 50').fetchall():
                visible_ids.add(r[0])
            for r in c.execute('SELECT id FROM round_history WHERE performance_ratio > 0 ORDER BY performance_ratio DESC LIMIT 50').fetchall():
                visible_ids.add(r[0])
            for r in c.execute('SELECT id FROM round_history WHERE wpm > 0 ORDER BY wpm DESC LIMIT 50').fetchall():
                visible_ids.add(r[0])

            # 2e. Recent rounds across all active rooms (past 48h)
            for r in c.execute("SELECT id FROM round_history WHERE timestamp >= datetime('now', '-2 days')").fetchall():
                visible_ids.add(r[0])

            # 2f. Tournament rounds
            for r in c.execute("SELECT id FROM round_history WHERE room_id LIKE 'tourn_%'").fetchall():
                visible_ids.add(r[0])

            # 2g. Preserve rounds referenced by word_finds so their replays remain accessible in Find Count
            for r in c.execute("SELECT DISTINCT round_history_id FROM word_finds WHERE round_history_id IS NOT NULL").fetchall():
                visible_ids.add(r[0])

            # 3. Purge any round not in visible_ids
            if visible_ids:
                all_ids = set(r[0] for r in c.execute('SELECT id FROM round_history').fetchall())
                stale_ids = list(all_ids - visible_ids)
                if stale_ids:
                    for i in range(0, len(stale_ids), 500):
                        chunk = stale_ids[i:i+500]
                        placeholders = ','.join(['?'] * len(chunk))
                        # Preserve player word finds into word_finds table before deleting round payload
                        try:
                            stale_rows = c.execute(f"SELECT user_id, words_json, timestamp, room_id, round_number FROM round_history WHERE id IN ({placeholders})", chunk).fetchall()
                            for uid, w_json, ts, r_id, r_num in stale_rows:
                                if uid and uid != -1:
                                    r_id_str = str(r_id or '').lower()
                                    if '24h' in r_id_str or '86400' in r_id_str or 'solo' in r_id_str:
                                        continue
                                    w_list = json.loads(w_json) if w_json else []
                                    for item in w_list:
                                        pts = item.get('points', 0) if isinstance(item, dict) else 0
                                        if pts <= 0:
                                            continue
                                        w_str = item.get('word', '').upper() if isinstance(item, dict) else str(item).upper()
                                        if w_str:
                                            # Find Count only displays the 10 most recent finders. Cap word_finds at 10 per word to prevent table bloat.
                                            cur_cnt = c.execute("SELECT COUNT(*) FROM word_finds WHERE word = ?", (w_str,)).fetchone()[0]
                                            if cur_cnt < 10:
                                                c.execute("INSERT INTO word_finds (word, user_id, timestamp, room_id, round_number) VALUES (?, ?, ?, ?, ?)",
                                                          (w_str, uid, ts, r_id, r_num))
                        except Exception as p_err:
                            print(f"[Cleanup] Error preserving word finds: {p_err}")
                        c.execute(f"DELETE FROM round_history WHERE id IN ({placeholders})", chunk)
                    print(f"[Cleanup] Pruned {len(stale_ids)} non-visible round_history records. Kept {len(visible_ids)} active visible records.")
                else:
                    print(f"[Cleanup] round_history clean: all {len(all_ids)} records currently in active visibility.")

            conn.commit()
    except Exception as e:
        print(f"[Cleanup] Error in prune_non_visible_round_history: {e}")

def _prune_non_visible_loop():
    import time as _time
    _time.sleep(5.0)  # Wait for startup
    while True:
        try:
            prune_non_visible_round_history()
        except Exception as _e:
            print(f"[Cleanup Loop] Error: {_e}")
        _time.sleep(21600)  # Runs every 6 hours

threading.Thread(target=_prune_non_visible_loop, daemon=True).start()

TOOLS_DICT_CACHE = {}

def _parse_new_word_date_tuple(d_str):
    try:
        parts = d_str.strip().split('/')
        if len(parts) == 3:
            return (int(parts[2]), int(parts[1]), int(parts[0]))
        parts = d_str.strip().split('-')
        if len(parts) == 3:
            return (int(parts[0]), int(parts[1]), int(parts[2]))
    except Exception:
        pass
    return (0, 0, 0)

def _load_top_new_aw_words(dict_dir, limit=10000):
    p = os.path.join(dict_dir, 'added_words_dates.txt')
    if not os.path.exists(p):
        return set()
    by_date = {}
    seen = set()
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            w = parts[0].upper()
            if w in seen:
                continue
            seen.add(w)
            d = parts[1] if len(parts) >= 2 else ''
            by_date.setdefault(d, []).append(w)
    ordered = []
    for d in sorted(by_date.keys(), key=_parse_new_word_date_tuple, reverse=True):
        ordered.extend(by_date[d])
        if len(ordered) >= limit:
            break
    return set(ordered[:limit])
COMBO_QUERY_CACHE = {}
LAST_ADDED_WORDS_MTIME = None

# --- HIGH-PERFORMANCE C-ACCELERATED MORPHEME METRIC & FEATURE EXTRACTOR ---
import ctypes
import bisect
from functools import lru_cache

_c_morpheme_lib = None

def _init_c_morpheme_metric():
    global _c_morpheme_lib
    if _c_morpheme_lib is not None:
        return _c_morpheme_lib
    
    so_path = os.path.join(os.path.dirname(__file__), 'morpheme_metric.so')
    c_src_path = os.path.join(os.path.dirname(__file__), 'morpheme_metric.c')
    
    # Auto-compile if .so missing
    if not os.path.exists(so_path) and os.path.exists(c_src_path):
        import subprocess
        for comp in ['gcc', 'clang', 'cc']:
            try:
                cmd = [comp, '-O3', '-shared', '-fPIC', c_src_path, '-o', so_path]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0:
                    print(f"[MorphemeEngine] Compiled morpheme_metric.so using {comp}")
                    break
            except Exception:
                continue

    if os.path.exists(so_path):
        try:
            lib = ctypes.CDLL(so_path)
            lib.c_calculate_morpheme_metric.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
            lib.c_calculate_morpheme_metric.restype = ctypes.c_int
            if hasattr(lib, 'c_build_word_features'):
                lib.c_build_word_features.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint8)
                ]
                lib.c_build_word_features.restype = None
            _c_morpheme_lib = lib
            print("[MorphemeEngine] Native C Morpheme Engine initialized successfully.")
            return _c_morpheme_lib
        except Exception as e:
            print(f"[MorphemeEngine] Failed to load morpheme_metric.so: {e}")
            _c_morpheme_lib = False
    else:
        _c_morpheme_lib = False
    return _c_morpheme_lib

def load_tools_dictionary(dict_name):
    """Load dictionary for tools into memory cache.
    Merges the 16+ supplementary word list (16plus.txt) into full standard dictionaries
    (ALL, NWL, CSW) while preserving exact list integrity for subset/new word lists."""
    global LAST_ADDED_WORDS_MTIME

    # Check for cache invalidation based on added_words.txt / added_words_dates.txt modification time
    added_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'added_words.txt')
    added_dates_path = os.path.join(os.path.dirname(__file__), 'dictionaries', 'added_words_dates.txt')
    curr_mtime = 0
    if os.path.exists(added_path):
        curr_mtime = max(curr_mtime, os.path.getmtime(added_path))
    if os.path.exists(added_dates_path):
        curr_mtime = max(curr_mtime, os.path.getmtime(added_dates_path))

    if LAST_ADDED_WORDS_MTIME is not None and curr_mtime != LAST_ADDED_WORDS_MTIME:
        print("[Tools] added_words files changed. Invalidating added_words tools dictionary cache.")
        TOOLS_DICT_CACHE.pop('added_words', None)
        TOOLS_DICT_CACHE.pop('AW', None)
        TOOLS_DICT_CACHE.pop('new_added', None)
        TOOLS_DICT_CACHE.pop('all_new', None)
        TOOLS_DICT_CACHE.pop('ALL', None)
        TOOLS_DICT_CACHE.pop('All', None)
        global LISTS_CACHE, COMBO_QUERY_CACHE
        LISTS_CACHE.clear()
        COMBO_QUERY_CACHE.clear()
        if word_validator:
            word_validator.get_use_added_words(force=False)

    LAST_ADDED_WORDS_MTIME = curr_mtime

    # Normalize aliases
    norm_dict = dict_name
    if norm_dict in ('All', 'ALL'): norm_dict = 'ALL'
    elif norm_dict in ('AW', 'added_words', 'Added Words'): norm_dict = 'added_words'
    elif norm_dict in ('CSW Only', 'csw_only'): norm_dict = 'csw_only'
    elif norm_dict in ('NWL Uniques', 'uniqueNWL'): norm_dict = 'uniqueNWL'
    elif norm_dict in ('New NWL Words', 'new_nwl'): norm_dict = 'new_nwl'
    elif norm_dict in ('New CSW Words', 'new_csw'): norm_dict = 'new_csw'
    elif norm_dict in ('New AW Words', 'new_added'): norm_dict = 'new_added'
    elif norm_dict in ('New All Words', 'All New Words', 'all_new'): norm_dict = 'all_new'

    cache_key = norm_dict
    if cache_key in TOOLS_DICT_CACHE:
        return TOOLS_DICT_CACHE[cache_key]

    dict_dir = os.path.join(os.path.dirname(__file__), 'dictionaries')

    if norm_dict == 'ALL':
        words = set()
        for d in ['NWL', 'CSW', 'new_NWL', 'new_CSW', 'custom_nwl', 'custom_csw']:
            p = os.path.join(dict_dir, f'{d}.txt')
            if os.path.exists(p):
                with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                    words.update(line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#'))
        # Add manually added words for ALL
        if word_validator and getattr(word_validator, 'added_words', None):
            words.update(word_validator.added_words)
        print(f"[Tools] Loaded ALL dictionary: {len(words)} unique words")
    elif norm_dict == 'added_words':
        words = word_validator.added_words.copy() if (word_validator and getattr(word_validator, 'added_words', None)) else set()
        print(f"[Tools] Loaded Added Words dictionary: {len(words)} unique words")
    elif norm_dict == 'csw_only':
        word_validator.ensure_csw_loaded()
        csw_words = getattr(word_validator, 'csw_words', set())
        nwl_words = getattr(word_validator, 'nwl_words', set())
        words = csw_words - nwl_words
        print(f"[Tools] Loaded CSW Only dictionary: {len(words)} unique words")
    elif norm_dict == 'uniqueNWL':
        p = os.path.join(dict_dir, 'uniqueNWL.txt')
        words = set()
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                words = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}
        elif word_validator and getattr(word_validator, 'unique_nwl_words', None):
            words = word_validator.unique_nwl_words.copy()
        print(f"[Tools] Loaded NWL Uniques dictionary: {len(words)} unique words")
    elif norm_dict == 'new_nwl':
        p = os.path.join(dict_dir, 'new_NWL.txt')
        words = set()
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                words = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}
        print(f"[Tools] Loaded New NWL Words dictionary: {len(words)} unique words")
    elif norm_dict == 'new_csw':
        p = os.path.join(dict_dir, 'new_CSW.txt')
        words = set()
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                words = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}
        print(f"[Tools] Loaded New CSW Words dictionary: {len(words)} unique words")
    elif norm_dict == 'new_added':
        words = _load_top_new_aw_words(dict_dir, limit=10000)
        print(f"[Tools] Loaded New AW Words dictionary: {len(words)} unique words")
    elif norm_dict == 'all_new':
        words = _load_top_new_aw_words(dict_dir, limit=10000)
        for new_f in ['new_NWL.txt', 'new_CSW.txt']:
            p = os.path.join(dict_dir, new_f)
            if os.path.exists(p):
                with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                    words.update(line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#'))
        print(f"[Tools] Loaded All New Words dictionary: {len(words)} unique words")
    else:
        dict_path = os.path.join(dict_dir, f'{norm_dict}.txt')
        words = set()
        try:
            print(f"[Tools] Loading dictionary: {dict_path}")
            with open(dict_path, 'r') as f:
                words = set(word.strip().upper() for word in f if word.strip())
            print(f"[Tools] Loaded {len(words)} words from {norm_dict}")
        except FileNotFoundError:
            print(f"[Tools] Dictionary file not found: {dict_path}")

        # Also load new / custom additions for specific dictionary
        extra_files = []
        if norm_dict == 'NWL':
            extra_files = ['new_NWL.txt', 'custom_nwl.txt']
        elif norm_dict == 'CSW':
            extra_files = ['new_CSW.txt', 'custom_csw.txt']

        for ext_f in extra_files:
            p = os.path.join(dict_dir, ext_f)
            if os.path.exists(p):
                with open(p, 'r') as f:
                    words.update(line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#'))

    # Merge supplementary 16+ word list (only for full standard dictionaries)
    if norm_dict in ['ALL', 'NWL', 'CSW']:
        long_path = os.path.join(dict_dir, '16plus.txt')
        try:
            with open(long_path, 'r') as f:
                long_words = {line.strip().upper() for line in f if line.strip()}
            words = words | long_words
            print(f"[Tools] Merged {len(long_words)} supplementary 16+ words into {norm_dict}")
        except FileNotFoundError:
            print(f"[Tools] 16plus.txt not found – skipping supplementary merge")

    if word_validator and not getattr(word_validator, 'use_offensive_words', False):
        words = words - getattr(word_validator, 'offensive_words', set())

    # --- OPTIMIZATION: PRE-CALCULATE FREQUENCY MATRIX & BITMASKS (C-ACCELERATED) ---
    import numpy as np
    word_list = sorted(list(words))
    count = len(word_list)
    
    matrix = np.zeros((count, 26), dtype=np.uint8)
    masks = np.zeros(count, dtype=np.uint32)
    lens = np.zeros(count, dtype=np.uint8)
    
    c_engine = _init_c_morpheme_metric()
    if c_engine and hasattr(c_engine, 'c_build_word_features') and count > 0:
        packed_bytes = ("\0".join(word_list) + "\0").encode('ascii', errors='ignore')
        offsets = np.zeros(count, dtype=np.int32)
        curr = 0
        for i, w in enumerate(word_list):
            offsets[i] = curr
            curr += len(w) + 1
            
        c_engine.c_build_word_features(
            ctypes.c_char_p(packed_bytes),
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.c_int(count),
            matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
    else:
        for i, word in enumerate(word_list):
            mask = 0
            for char in word:
                if 'A' <= char <= 'Z':
                    c_idx = ord(char) - ord('A')
                    matrix[i, c_idx] += 1
                    mask |= (1 << c_idx)
            masks[i] = mask
            lens[i] = len(word)
    
    result = {
        'words': word_list,
        'set': words,
        'matrix': matrix,
        'lens': lens,
        'masks': masks
    }
    TOOLS_DICT_CACHE[cache_key] = result
    return result

def warm_up_server_resources():
    global STARTUP_WARMUP_COMPLETE
    try:
        import time
        # Grace period: allow Waitress to bind, accept initial connections, and serve clients immediately
        time.sleep(10.0)
        print("[Warmup] Starting background pre-warming for Tools and Dictionaries...")
        
        # 1. Authoritative pre-load of CSW dictionary into WordValidator
        word_validator.ensure_csw_loaded()
        
        # 2. Authoritative pre-load of Definitions and Pronunciations into memory
        print("[Warmup] Pre-loading Definitions and Pronunciations...")
        load_definitions()
        load_pronunciations()
        
        # 3. Tools dictionary caches (NWL, CSW, ALL, added_words, ...) are NOT pre-loaded: they cost ~600MB RAM
        #    and are loaded lazily by load_tools_dictionary() the first time the Tools page needs them.
        # 4. Pre-initialize native C morpheme metric engine
        _init_c_morpheme_metric()

        # 5. Pre-warm WordNet for instant common noun calculation
        try:
            from nltk.corpus import wordnet as wn
            wn.synsets('apple', pos=wn.NOUN)
        except Exception:
            pass
            
        STARTUP_WARMUP_COMPLETE = True
        print("[Warmup] Background warming completed successfully!")
    except Exception as warmup_err:
        print(f"[Warmup] Error during warmup: {warmup_err}")
        STARTUP_WARMUP_COMPLETE = True

threading.Thread(target=warm_up_server_resources, daemon=True).start()

def calculate_morpheme_metric_py(source, target, limit=3):
    s_len, t_len = len(source), len(target)
    if s_len == 0 or t_len == 0: return 99, 0
    if target in source: return 0, t_len

    # LCS (Linearity)
    prev = [0] * (t_len + 1)
    curr = [0] * (t_len + 1)
    for char_s in source:
        for j in range(1, t_len + 1):
            if char_s == target[j-1]:
                curr[j] = prev[j-1] + 1
            else:
                p_v = prev[j]
                c_v = curr[j-1]
                curr[j] = p_v if p_v > c_v else c_v
        prev[:] = curr
    
    linearity = prev[t_len]
    if linearity == 0 or t_len - linearity > limit:
        return 99, linearity

    best_mp = limit + 1

    char_to_s_indices = {}
    for idx, char in enumerate(source):
        if char not in char_to_s_indices:
            char_to_s_indices[char] = []
        char_to_s_indices[char].append(idx)

    def backtrack(t_idx, used_mask, m_len, min_s, max_s, tails):
        nonlocal best_mp

        if (t_idx - m_len) >= best_mp:
            return

        if m_len > 0:
            relocations = m_len - len(tails)
            paid_deletions = (max_s - min_s + 1) - m_len
            min_cost = relocations + paid_deletions + (t_idx - m_len)
            if min_cost >= best_mp:
                return

        if t_idx == t_len:
            if m_len > 0:
                relocations = m_len - len(tails)
                paid_deletions = (max_s - min_s + 1) - m_len
                actual_cost = relocations + paid_deletions + (t_len - m_len)
                if actual_cost < best_mp:
                    best_mp = actual_cost
            return

        char = target[t_idx]
        if char in char_to_s_indices:
            for s_idx in char_to_s_indices[char]:
                if not (used_mask & (1 << s_idx)):
                    idx_b = bisect.bisect_left(tails, s_idx)
                    if idx_b == len(tails):
                        new_tails = tails + (s_idx,)
                    else:
                        new_tails = tails[:idx_b] + (s_idx,) + tails[idx_b+1:]

                    new_min = s_idx if m_len == 0 else (min_s if min_s < s_idx else s_idx)
                    new_max = s_idx if m_len == 0 else (max_s if max_s > s_idx else s_idx)

                    backtrack(t_idx + 1, used_mask | (1 << s_idx), m_len + 1, new_min, new_max, new_tails)

        backtrack(t_idx + 1, used_mask, m_len, min_s, max_s, tails)

    backtrack(0, 0, 0, 99, -1, ())
    return best_mp, linearity

@lru_cache(maxsize=32768)
def calculate_morpheme_metric(source, target, limit=3):
    lib = _init_c_morpheme_metric()
    if lib:
        s_b = source.encode('ascii')
        t_b = target.encode('ascii')
        return lib.c_calculate_morpheme_metric(s_b, t_b, limit), 0
    return calculate_morpheme_metric_py(source, target, limit)


def is_plural_or_inflection(w1, w2):
    """
    Returns True if w1 and w2 are grammatical inflections or plurals of each other.
    E.g. WASTRIE and WASTRIES (+S), WALK and WALKED (+ED), WALK and WALKING (+ING),
    FAST and FASTER (+ER), FAST and FASTEST (+EST), BERRY and BERRIES (Y -> IES).
    """
    if not w1 or not w2 or w1 == w2:
        return False
    a, b = (w1, w2) if len(w1) <= len(w2) else (w2, w1)
    len_diff = len(b) - len(a)
    
    # 1. Direct suffix additions
    if len_diff == 1 and b == a + 'S':
        return True
    if len_diff == 1 and b == a + 'D' and a.endswith('E'):
        return True
    if len_diff == 1 and b == a + 'R' and a.endswith('E') and not a.endswith('IE'):
        return True
    if len_diff == 2 and b == a + 'ES':
        return True
    if len_diff == 2 and b == a + 'ED':
        return True
    if len_diff == 2 and b == a + 'ER':
        return True
    if len_diff == 2 and b == a + 'ST' and a.endswith('E') and not a.endswith('IE'):
        return True
    if len_diff == 3 and b == a + 'EST':
        return True
    if len_diff == 3 and b == a + 'ING':
        return True
        
    # 2. Vowel elision before suffixes (drop final E)
    if a.endswith('E') and not a.endswith('IE'):
        root = a[:-1]
        if b in (root + 'ING', root + 'ED', root + 'ER', root + 'EST'):
            return True
    if a.endswith('IE'):
        if b == a[:-2] + 'YING':
            return True
            
    # 3. Y to IES / IED / IER / IEST
    if a.endswith('Y'):
        root = a[:-1]
        if b in (root + 'IES', root + 'IED', root + 'IER', root + 'IEST'):
            return True
            
    # 4. Consonant doubling before -ED, -ING, -ER, -EST
    if len(a) >= 3 and a[-1] not in 'AEIOU':
        c = a[-1]
        if b in (a + c + 'ED', a + c + 'ING', a + c + 'ER', a + c + 'EST'):
            return True
            
    return False


def is_already_present_excluded(w1, w2):
    """
    Additional exclusions for MP Word Explorer when Maneuver is 'Already Present':
    excludes -IC, -AL, pluralized/agentive inflections like -RS/-ERS/-INGS,
    and common prefix derivations like RE- (e.g. INVOKERS -> INVOKE, REINVOKE -> INVOKE).
    """
    if not w1 or not w2 or w1 == w2:
        return False
    if is_plural_or_inflection(w1, w2):
        return True
    w1_u, w2_u = w1.upper(), w2.upper()
    a, b = (w1_u, w2_u) if len(w1_u) <= len(w2_u) else (w2_u, w1_u)

    # -IC / -ICS
    if b in (a + 'IC', a + 'ICS'):
        return True
    if len(a) >= 3 and a[-1] not in 'AEIOU':
        c = a[-1]
        if b in (a + c + 'IC', a + c + 'ICS'):
            return True

    # -AL / -ALS / -ALLY
    if b in (a + 'AL', a + 'ALS', a + 'ALLY'):
        return True

    # Pluralized agentive / participle / adverbial / adjective inflections (-RS, -ERS, -INGS, -LY, -NESS, -LESS, -FUL)
    if a.endswith('E') and not a.endswith('IE') and b == a + 'RS':
        return True
    if b in (a + 'ERS', a + 'INGS', a + 'LY', a + 'NESS', a + 'LESS', a + 'FUL', a + 'FULS'):
        return True
    if len(a) >= 3 and a[-1] not in 'AEIOU':
        c = a[-1]
        if b == a + c + 'ERS':
            return True

    # Common prefix derivations (e.g. REINVOKE -> INVOKE)
    if b in ('RE' + a, 'RE' + a + 'S', 'RE' + a + 'D', 'UN' + a, 'UN' + a + 'S', 'DIS' + a, 'MIS' + a, 'PRE' + a, 'NON' + a):
        return True

    return False


def check_and_add_mp(mp_groups, source_len, target_len, mp, word):
    """Applies filtering logic for Morpheme Procedure combinations."""
    # mp_groups is a dict of sets
    added = False
    
    if source_len == 3:
        if target_len >= 3: added = True
    elif source_len == 4:
        if target_len >= 4: added = True
    elif source_len == 5:
        if target_len >= 4 and mp <= 3:
            if mp >= 3:
                if target_len >= 5: added = True
            else:
                added = True
    elif source_len == 6:
        if target_len >= 4 and mp <= 3:
            if mp >= 3:
                if target_len >= 5: added = True
            else:
                added = True
    elif source_len == 7:
        if target_len >= 5 and mp <= 4:
            if mp >= 4:
                if target_len >= 8: added = True
            else:
                added = True
    elif source_len == 8:
        if target_len >= 5 and mp <= 4:
            added = True
    elif source_len >= 9:
        if target_len >= 5 and mp <= 5:
             if mp >= 5:
                 if target_len >= 8: added = True
             else:
                 added = True
    
    if added and mp in mp_groups:
        mp_groups[mp].add(word)

def check_and_add_lic(lic_groups, count, target_len, word):
    if count not in lic_groups: lic_groups[count] = set()
    if target_len <= count + 4:
        lic_groups[count].add(word)

COMBO_QUERY_CACHE = {} # LRU cache of search results for instant return
COMBO_EXPLORER_CACHE = {} # (dict_name, length, target_mp) -> list of verified words


def get_combo_payload_for_word(search_term, dict_name):
    # Check server cache for instant response (< 1ms)
    cache_key = (search_term, dict_name)
    if cache_key in COMBO_QUERY_CACHE:
        return COMBO_QUERY_CACHE[cache_key], 200
    
    dict_data = load_tools_dictionary(dict_name)
    if not dict_data:
        return {'error': f'Dictionary {dict_name} not found'}, 404

    import numpy as np
    word_list = dict_data['words']
    dict_matrix = dict_data['matrix']
    dict_lens = dict_data['lens']
    dict_masks = dict_data['masks']
    
    source_len = len(search_term)
    search_term_rev = search_term[::-1]
    
    # Vectorized Search Vector & Mask
    s_vec = np.zeros(26, dtype=np.uint8)
    s_mask = 0
    for char in search_term:
        if 'A' <= char <= 'Z':
            c_idx = ord(char) - ord('A')
            s_vec[c_idx] += 1
            s_mask |= (1 << c_idx)
    
    # 1. BITMASK FILTER (Extremely Fast Vectorized Bit Count)
    mask_intersection = dict_masks & s_mask
    m = mask_intersection.astype(np.uint32)
    m = (m & 0x55555555) + ((m >> 1) & 0x55555555)
    m = (m & 0x33333333) + ((m >> 2) & 0x33333333)
    m = (m & 0x0F0F0F0F) + ((m >> 4) & 0x0F0F0F0F)
    m = (m & 0x00FF00FF) + ((m >> 8) & 0x00FF00FF)
    m = (m & 0x0000FFFF) + ((m >> 16) & 0x0000FFFF)
    passed_mask = (m >= 3)
    
    # 2. VECTORIZED PRUNING
    shared_counts = np.minimum(dict_matrix, s_vec).sum(axis=1)
    dict_lens_int = dict_lens.astype(np.int16)
    
    max_mp = 3
    if source_len >= 8:
        mp_len_mask = (dict_lens_int >= 5)
    elif source_len >= 5:
        mp_len_mask = (dict_lens_int >= 4)
    else:
        mp_len_mask = (dict_lens_int >= 3)

    candidates_mp = np.where(
        passed_mask & 
        (np.abs(dict_lens_int - source_len) <= 3) & 
        (shared_counts >= dict_lens_int - max_mp) &
        mp_len_mask
    )[0]
    
    min_lic_shared = 3 if source_len <= 5 else (4 if source_len <= 6 else 5)
    candidates_lic = np.where(
        (dict_lens_int <= source_len + 4) & 
        (shared_counts >= dict_lens_int - 4) &
        (shared_counts >= min_lic_shared)
    )[0]
    
    candidates = np.union1d(candidates_mp, candidates_lic)
    candidate_shared = shared_counts[candidates]
    candidate_lens = dict_lens_int[candidates]
    candidate_len_diff = np.abs(candidate_lens - source_len)
    lower_bound = candidate_lens - candidate_shared
    sort_order = np.lexsort((candidate_len_diff, -candidate_shared, lower_bound))
    sorted_candidates = candidates[sort_order]
    
    mp_groups = {i: set() for i in range(max_mp + 1)}
    lic_groups = {}
    
    min_sub_len = 4 if source_len >= 5 else 3
    for l in range(min_sub_len, source_len + 1):
        for start in range(source_len - l + 1):
            sub1 = search_term[start:start+l]
            if sub1 != search_term and sub1 in dict_data['set'] and not is_plural_or_inflection(search_term, sub1):
                mp_groups[0].add(sub1)
            sub2 = search_term_rev[start:start+l]
            if sub2 != search_term and sub2 in dict_data['set'] and not is_plural_or_inflection(search_term, sub2):
                mp_groups[0].add(sub2)
    
    c_engine = _init_c_morpheme_metric()
    s_bytes = search_term.encode('ascii') if c_engine else None

    for idx in sorted_candidates:
        word = word_list[idx]
        if word == search_term:
            continue
        target_len = int(dict_lens[idx])
        shared_count = int(shared_counts[idx])
            
        if np.abs(target_len - source_len) <= 3 and shared_count >= target_len - max_mp:
            if not is_plural_or_inflection(search_term, word):
                if c_engine:
                    w_bytes = word.encode('ascii')
                    best_mp = c_engine.c_calculate_morpheme_metric(s_bytes, w_bytes, max_mp)
                    if best_mp > 1:
                        w_rev_bytes = word[::-1].encode('ascii')
                        m2 = c_engine.c_calculate_morpheme_metric(s_bytes, w_rev_bytes, best_mp - 1)
                        if m2 < best_mp:
                            best_mp = m2
                else:
                    best_mp, _ = calculate_morpheme_metric_py(search_term, word, limit=max_mp)
                    if best_mp > 1:
                        m2, _ = calculate_morpheme_metric_py(search_term, word[::-1], limit=best_mp - 1)
                        if m2 < best_mp:
                            best_mp = m2

                if best_mp <= max_mp:
                    check_and_add_mp(mp_groups, source_len, target_len, best_mp, word)
            
        if target_len <= source_len + 4 and shared_count >= target_len - 4 and shared_count >= min_lic_shared:
            check_and_add_lic(lic_groups, shared_count, target_len, word)

    for k in mp_groups:
        mp_groups[k] = sorted(list(mp_groups[k]), key=lambda x: (-len(x), x))
        
    for k in lic_groups:
        lic_groups[k] = sorted(list(lic_groups[k]), key=lambda x: (len(x), x))
    
    result_payload = {
        'mp_groups': mp_groups, 
        'lic_groups': lic_groups
    }

    if len(COMBO_QUERY_CACHE) >= 4096:
        COMBO_QUERY_CACHE.clear()
    COMBO_QUERY_CACHE[cache_key] = result_payload

    return result_payload, 200


def is_valid_mp_target_len(source_len, target_len, mp):
    if target_len == 4:
        return False
    if source_len == 3:
        return target_len >= 3
    elif source_len == 4:
        return target_len >= 4
    elif source_len == 5:
        if target_len >= 4 and (mp == 'all' or mp <= 3):
            return (target_len >= 5) if (mp != 'all' and mp >= 3) else True
    elif source_len == 6:
        if target_len >= 4 and (mp == 'all' or mp <= 3):
            return (target_len >= 5) if (mp != 'all' and mp >= 3) else True
    elif source_len == 7:
        if target_len >= 5 and (mp == 'all' or mp <= 4):
            return (target_len >= 8) if (mp != 'all' and mp >= 4) else True
    elif source_len == 8:
        return target_len >= 5 and (mp == 'all' or mp <= 4)
    elif source_len >= 9:
        if target_len >= 5 and (mp == 'all' or mp <= 5):
            return (target_len >= 8) if (mp != 'all' and mp >= 5) else True
    return False


def is_valid_candidate(w, cand, target_mp, direction, target_diff, dict_set, c_engine):
    if cand == w:
        return False
    target_len = len(cand)
    source_len = len(w)
    if target_len == 4:
        return False
    if target_diff is not None and abs(source_len - target_len) != target_diff:
        return False
    if not is_valid_mp_target_len(source_len, target_len, target_mp):
        return False
    if cand not in dict_set:
        return False
    if is_plural_or_inflection(w, cand):
        return False

    s_b = w.encode('ascii')
    cand_b = cand.encode('ascii')
    cand_rev_b = cand[::-1].encode('ascii')
    max_check = 3 if target_mp == 'all' else target_mp

    if direction == 'forwards':
        mp = c_engine.c_calculate_morpheme_metric(s_b, cand_b, max_check) if c_engine else calculate_morpheme_metric_py(w, cand, max_check)[0]
        return (mp <= 3) if target_mp == 'all' else (mp == target_mp)
    elif direction == 'backwards':
        mp = c_engine.c_calculate_morpheme_metric(s_b, cand_rev_b, max_check) if c_engine else calculate_morpheme_metric_py(w, cand[::-1], max_check)[0]
        return (mp <= 3) if target_mp == 'all' else (mp == target_mp)
    else:
        mp1 = c_engine.c_calculate_morpheme_metric(s_b, cand_b, max_check) if c_engine else calculate_morpheme_metric_py(w, cand, max_check)[0]
        if mp1 == target_mp or (target_mp == 'all' and mp1 <= 3):
            return True
        mp2 = c_engine.c_calculate_morpheme_metric(s_b, cand_rev_b, max_check) if c_engine else calculate_morpheme_metric_py(w, cand[::-1], max_check)[0]
        return (mp2 <= 3) if target_mp == 'all' else (mp2 == target_mp)


def check_word_has_mp(w, target_mp, dict_data, c_engine, dict_matrix, dict_lens_int, dict_masks, word_list, direction='both', base_dict_name='CSW', target_diff=None):
    """Fast, accurate check whether word w has at least one valid (non-plural, non-inflection) match at target_mp with optional target_diff."""
    source_len = len(w)
    dict_set = dict_data['set']
    common_chars = 'ETAOINSHRDLCUMWFGYPBVKJXQZ'

    # 0 MP
    if target_mp in (0, 'all'):
        if target_diff is None or target_diff == 0:
            if direction in ('both', 'backwards'):
                if is_valid_candidate(w, w[::-1], 0, direction, target_diff, dict_set, c_engine):
                    return True
        diffs = [target_diff] if target_diff is not None else [1, 2, 3]
        for d in diffs:
            if d == 0:
                continue
            sub_len = source_len - d
            if is_valid_mp_target_len(source_len, sub_len, 0):
                for start in range(source_len - sub_len + 1):
                    if direction in ('both', 'forwards'):
                        if is_valid_candidate(w, w[start:start+sub_len], 0, direction, target_diff, dict_set, c_engine):
                            return True
                    if direction in ('both', 'backwards'):
                        if is_valid_candidate(w, w[::-1][start:start+sub_len], 0, direction, target_diff, dict_set, c_engine):
                            return True

    dirs = [w] if direction == 'forwards' else ([w[::-1]] if direction == 'backwards' else [w, w[::-1]])

    # 1 MP
    if target_mp in (1, 'all'):
        for s in dirs:
            # 1. Single letter relocation (diff 0)
            if target_diff is None or target_diff == 0:
                for i in range(len(s)):
                    ch = s[i]
                    rem = s[:i] + s[i+1:]
                    for j in range(len(rem) + 1):
                        if j != i and j != i - 1:
                            cand = rem[:j] + ch + rem[j:]
                            if is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                                return True

            # 2. Extremity substitution (diff 0)
            if target_diff is None or target_diff == 0:
                orig0, orig_end = s[0], s[-1]
                for c in common_chars:
                    if c != orig0:
                        cand = c + s[1:]
                        if is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                            return True
                    if c != orig_end:
                        cand = s[:-1] + c
                        if is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                            return True

            # 3. Extremity drop + insert (diffs 0, 1, 2, 3)
            allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
            for d in allowed_diffs:
                sub_len = source_len - 1 - d
                if sub_len >= 4:
                    for start in range(source_len - sub_len + 1):
                        sub = s[start:start+sub_len]
                        for i in range(len(sub) + 1):
                            for c in common_chars:
                                cand = sub[:i] + c + sub[i:]
                                if cand in dict_set and is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                                    return True

            # 4. Insertion (diff 1)
            if target_diff is None or target_diff == 1:
                for i in range(len(s) + 1):
                    for c in common_chars:
                        cand = s[:i] + c + s[i:]
                        if cand in dict_set and is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                            return True

            # 5. Interior deletion (diff 1)
            if (target_diff is None or target_diff == 1) and source_len > 5:
                for i in range(1, len(s) - 1):
                    cand = s[:i] + s[i+1:]
                    if is_valid_candidate(w, cand, 1, direction, target_diff, dict_set, c_engine):
                        return True

    # 2 MP
    if target_mp in (2, 'all'):
        for s in dirs:
            # Interior substitution (diff 0)
            if (target_diff is None or target_diff == 0) and source_len > 4:
                for i in range(1, len(s) - 1):
                    orig = s[i]
                    for c in common_chars:
                        if c != orig:
                            cand = s[:i] + c + s[i+1:]
                            if cand in dict_set and is_valid_candidate(w, cand, 2, direction, target_diff, dict_set, c_engine):
                                return True

            # Drop extremity + interior substitution (diff 1, 2, 3)
            allowed_diffs = [target_diff] if target_diff is not None else [1, 2, 3]
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len > 4:
                    for start in (0, source_len - sub_len):
                        sub = s[start:start+sub_len]
                        for i in range(1, len(sub) - 1):
                            orig = sub[i]
                            for c in common_chars:
                                if c != orig:
                                    cand = sub[:i] + c + sub[i+1:]
                                    if cand in dict_set and is_valid_candidate(w, cand, 2, direction, target_diff, dict_set, c_engine):
                                        return True

            # 2 insertions (diff 2)
            if (target_diff is None or target_diff == 2):
                for i in range(len(s) + 1):
                    for c1 in ('S', 'E', 'D', 'R', 'A', 'I', 'O'):
                        sub = s[:i] + c1 + s[i:]
                        for j in range(len(sub) + 1):
                            for c2 in ('S', 'E', 'D', 'R', 'A', 'I', 'O'):
                                cand = sub[:j] + c2 + sub[j:]
                                if cand in dict_set and is_valid_candidate(w, cand, 2, direction, target_diff, dict_set, c_engine):
                                    return True

            # 2 interior deletions (diff 2)
            if (target_diff is None or target_diff == 2) and source_len > 6:
                for i in range(1, len(s) - 2):
                    for j in range(i + 1, len(s) - 1):
                        cand = s[:i] + s[i+1:j] + s[j+1:]
                        if is_valid_candidate(w, cand, 2, direction, target_diff, dict_set, c_engine):
                            return True

    # 3 MP
    if target_mp in (3, 'all'):
        for s in dirs:
            # 2 interior substitutions (diff 0)
            if (target_diff is None or target_diff == 0) and source_len > 5:
                for i in range(1, min(len(s) - 2, 4)):
                    for j in range(i + 1, min(len(s) - 1, 6)):
                        for c1 in ('E', 'A', 'I', 'O', 'S', 'T', 'R'):
                            if c1 != s[i]:
                                for c2 in ('E', 'A', 'I', 'O', 'S', 'T', 'R'):
                                    if c2 != s[j]:
                                        cand = s[:i] + c1 + s[i+1:j] + c2 + s[j+1:]
                                        if cand in dict_set and is_valid_candidate(w, cand, 3, direction, target_diff, dict_set, c_engine):
                                            return True

    return False


def _classify_pair_maneuvers(source, target, limit=3, exact_mp=None, return_counts=False):
    """Classify the maneuver types (and optional per-maneuver MP counts) for a directed pair (source -> target)."""
    counts = {} if return_counts else None
    types = set()
    if not source or not target:
        return counts if return_counts else types
    if target in source:
        if exact_mp is not None and exact_mp != 0:
            return counts if return_counts else types
        if return_counts:
            counts['already_present'] = {0}
            return counts
        types.add('already_present')
        return types
    if exact_mp is not None:
        limit = exact_mp

    s_len, t_len = len(source), len(target)
    char_to_s_indices = {}
    for idx, ch in enumerate(source):
        char_to_s_indices.setdefault(ch, []).append(idx)

    best_mp = limit + 1
    best_ops = []

    def backtrack(t_idx, used_mask, m_len, min_s, max_s, tails, pairs):
        nonlocal best_mp, best_ops
        if (t_idx - m_len) > best_mp:
            return
        if m_len > 0:
            rel = m_len - len(tails)
            pdel = (max_s - min_s + 1) - m_len
            if rel + pdel + (t_idx - m_len) > best_mp:
                return
        if t_idx == t_len:
            if m_len > 0:
                rel = m_len - len(tails)
                pdel = (max_s - min_s + 1) - m_len
                ins = t_len - m_len
                cost = rel + pdel + ins
                if cost < best_mp:
                    best_mp = cost
                    best_ops = [(rel, pdel, ins, pairs)]
                elif cost == best_mp:
                    best_ops.append((rel, pdel, ins, pairs))
            return
        ch = target[t_idx]
        if ch in char_to_s_indices:
            for s_idx in char_to_s_indices[ch]:
                if not (used_mask & (1 << s_idx)):
                    idx_b = bisect.bisect_left(tails, s_idx)
                    new_tails = tails + (s_idx,) if idx_b == len(tails) else tails[:idx_b] + (s_idx,) + tails[idx_b+1:]
                    new_min = s_idx if m_len == 0 else (min_s if min_s < s_idx else s_idx)
                    new_max = s_idx if m_len == 0 else (max_s if max_s > s_idx else s_idx)
                    backtrack(t_idx + 1, used_mask | (1 << s_idx), m_len + 1, new_min, new_max, new_tails, pairs + ((s_idx, t_idx),))
        backtrack(t_idx + 1, used_mask, m_len, min_s, max_s, tails, pairs)

    backtrack(0, 0, 0, 99, -1, (), ())
    if exact_mp is not None and best_mp != exact_mp:
        return counts if return_counts else types
    if best_mp == 1 and any(rel == 0 and pdel == 1 and ins == 0 for rel, pdel, ins, _ in best_ops):
        if return_counts:
            counts['removal'] = {1}
            return counts
        return {'removal'}
    for rel, pdel, ins, pairs in best_ops:
        if ins > 0:
            types.add('insertion')
            if return_counts:
                counts.setdefault('insertion', set()).add(ins)
        if pdel > 0:
            types.add('removal')
            if return_counts:
                counts.setdefault('removal', set()).add(pdel)

        has_adj_swap = False
        adj_swaps = 0
        if rel > 0:
            for k in range(len(pairs) - 1):
                s_a, t_a = pairs[k]
                s_b, t_b = pairs[k + 1]
                if t_b == t_a + 1 and s_a == s_b + 1:
                    has_adj_swap = True
                    adj_swaps += 1
                    types.add('switch_adjacent')
            if return_counts and adj_swaps > 0:
                counts.setdefault('switch_adjacent', set()).add(adj_swaps)
            if not (rel == 1 and pdel == 0 and ins == 0 and has_adj_swap):
                types.add('relocation')
                if return_counts:
                    rel_cnt = rel - adj_swaps
                    if rel_cnt > 0:
                        counts.setdefault('relocation', set()).add(rel_cnt)

        if pairs:
            matched_s = {s for s, _ in pairs}
            if best_mp == 1 and s_len == t_len and ((pairs[0] == (1, 1) and min(matched_s) == 1) or (pairs[-1] == (s_len - 2, t_len - 2) and max(matched_s) == s_len - 2)):
                types.add('switch_replace')
                if return_counts:
                    counts.setdefault('switch_replace', set()).add(1)
            else:
                rep_mp = 0
                for k in range(len(pairs) - 1):
                    s_a, t_a = pairs[k]
                    s_b, t_b = pairs[k + 1]
                    if s_b - s_a > 1 and t_b - t_a > 1 and any(s not in matched_s for s in range(s_a + 1, s_b)):
                        types.add('switch_replace')
                        rep_mp += 2
                if return_counts and rep_mp > 0:
                    counts.setdefault('switch_replace', set()).add(rep_mp)
    return counts if return_counts else types


def classify_combo_maneuvers(source, target, direction='both', limit=3, target_mp=None, return_counts=False):
    """Return maneuver types (or per-maneuver MP count sets) matching (source -> target) for the given direction."""
    exact_mp = target_mp if isinstance(target_mp, int) else None
    if return_counts:
        merged = {}
        if direction in ('forwards', 'both'):
            for k, v in _classify_pair_maneuvers(source, target, limit, exact_mp=exact_mp, return_counts=True).items():
                merged.setdefault(k, set()).update(v)
        if direction in ('backwards', 'both'):
            for k, v in _classify_pair_maneuvers(source, target[::-1], limit, exact_mp=exact_mp, return_counts=True).items():
                merged.setdefault(k, set()).update(v)
        return merged
    types = set()
    if direction in ('forwards', 'both'):
        types |= _classify_pair_maneuvers(source, target, limit, exact_mp=exact_mp)
    if direction in ('backwards', 'both'):
        types |= _classify_pair_maneuvers(source, target[::-1], limit, exact_mp=exact_mp)
    return types


def _get_del1_map(dict_data, target_len):
    cache = dict_data.setdefault('_del1_cache', {})
    if target_len in cache:
        return cache[target_len]
    dmap = {}
    for tw in dict_data['words']:
        if len(tw) == target_len:
            for j in range(target_len):
                key = tw[:j] + tw[j+1:]
                dmap.setdefault(key, []).append(tw)
    cache[target_len] = dmap
    return dmap

def _get_anagram_map(dict_data, target_len):
    cache = dict_data.setdefault('_anagram_cache', {})
    if target_len in cache:
        return cache[target_len]
    amap = {}
    for tw in dict_data['words']:
        if len(tw) == target_len:
            amap.setdefault(''.join(sorted(tw)), []).append(tw)
    cache[target_len] = amap
    return amap

def _get_del1_sorted_map(dict_data, target_len):
    cache = dict_data.setdefault('_del1_sorted_cache', {})
    if target_len in cache:
        return cache[target_len]
    dmap = {}
    for tw in dict_data['words']:
        if len(tw) == target_len:
            for j in range(target_len):
                key = ''.join(sorted(tw[:j] + tw[j+1:]))
                dmap.setdefault(key, []).append(tw)
    cache[target_len] = dmap
    return dmap


def _get_del2_map(dict_data, target_len):
    cache = dict_data.setdefault('_del2_cache', {})
    if target_len in cache:
        return cache[target_len]
    dmap = {}
    for tw in dict_data['words']:
        if len(tw) == target_len:
            for i in range(target_len - 1):
                for j in range(i + 1, target_len):
                    key = tw[:i] + tw[i+1:j] + tw[j+1:]
                    dmap.setdefault(key, []).append(tw)
    cache[target_len] = dmap
    return dmap


def check_word_has_maneuver(w, maneuver, target_mp, dict_data, c_engine, dict_matrix, dict_lens_int, dict_masks, word_list, direction='both', base_dict_name='CSW', target_diff=None, maneuver_count=None):
    """Fast check whether word w has at least one valid match for the given maneuver, mp, direction, diff, and maneuver_count."""
    if not maneuver or maneuver == 'all':
        return check_word_has_mp(w, target_mp, dict_data, c_engine, dict_matrix, dict_lens_int, dict_masks, word_list, direction, base_dict_name, target_diff=target_diff)

    source_len = len(w)
    if source_len == 4:
        return False
    dict_set = dict_data['set']
    common_chars = 'ETAOINSHRDLCUMWFGYPBVKJXQZ'
    dirs = [w] if direction == 'forwards' else ([w[::-1]] if direction == 'backwards' else [w, w[::-1]])

    def _matches(cand):
        if cand not in dict_set:
            return False
        if not is_valid_candidate(w, cand, target_mp, direction, target_diff, dict_set, c_engine):
            return False
        if maneuver_count is not None:
            return maneuver_count in classify_combo_maneuvers(w, cand, direction, target_mp=target_mp, return_counts=True).get(maneuver, ())
        return maneuver in classify_combo_maneuvers(w, cand, direction, target_mp=target_mp)

    if maneuver == 'already_present':
        if target_mp not in (0, 'all'):
            return False
        if target_diff is None or target_diff == 0:
            if direction in ('both', 'backwards') and is_valid_candidate(w, w[::-1], 0, direction, target_diff, dict_set, c_engine) and not is_already_present_excluded(w, w[::-1]):
                return True
        diffs = [target_diff] if target_diff is not None else [1, 2, 3]
        for d in diffs:
            if d == 0:
                continue
            sub_len = source_len - d
            if is_valid_mp_target_len(source_len, sub_len, 0):
                for start in range(source_len - sub_len + 1):
                    for s in dirs:
                        cand = s[start:start+sub_len]
                        if is_valid_candidate(w, cand, 0, direction, target_diff, dict_set, c_engine) and not is_already_present_excluded(w, cand):
                            return True
        return False

    if maneuver == 'switch_adjacent':
        if target_mp not in (1, 2, 3, 'all'):
            return False
        allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
        for s in dirs:
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len >= 5 or (d == 0 and sub_len >= 3):
                    for start in range(source_len - sub_len + 1):
                        sub = s[start:start + sub_len]
                        for i in range(sub_len - 1):
                            if sub[i] != sub[i + 1] and _matches(sub[:i] + sub[i + 1] + sub[i] + sub[i + 2:]):
                                return True
        if target_mp in (2, 3, 'all'):
            seen_adj = set()
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len >= 5 or (d == 0 and sub_len >= 3):
                    amap = _get_anagram_map(dict_data, sub_len)
                    for start in range(source_len - sub_len + 1):
                        key = ''.join(sorted(w[start:start + sub_len]))
                        cands = amap.get(key)
                        if cands:
                            for cand in cands:
                                if cand not in seen_adj:
                                    seen_adj.add(cand)
                                    if _matches(cand):
                                        return True
                    if maneuver_count in (None, 1, 2):
                        smap = _get_del1_sorted_map(dict_data, sub_len)
                        for start in range(source_len - sub_len + 1):
                            sub = w[start:start + sub_len]
                            for i in range(sub_len):
                                key = ''.join(sorted(sub[:i] + sub[i + 1:]))
                                cands = smap.get(key)
                                if cands:
                                    for cand in cands:
                                        if cand not in seen_adj:
                                            seen_adj.add(cand)
                                            if _matches(cand):
                                                return True
        return False

    if maneuver == 'switch_replace':
        allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
        for s in dirs:
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len >= 5 or (d == 0 and sub_len >= 3):
                    for start in range(source_len - sub_len + 1):
                        sub = s[start:start + sub_len]
                        if target_mp in (1, 'all'):
                            orig0, orig_end = sub[0], sub[-1]
                            for c in common_chars:
                                if c != orig0 and _matches(c + sub[1:]):
                                    return True
                                if c != orig_end and _matches(sub[:-1] + c):
                                    return True
                        if target_mp in (2, 3, 'all') and not (target_mp == 3 and d == 0) and sub_len > 4:
                            for i in range(1, sub_len - 1):
                                orig = sub[i]
                                for c in common_chars:
                                    if c != orig and _matches(sub[:i] + c + sub[i + 1:]):
                                        return True
        if target_mp in (3, 'all'):
            for s in dirs:
                for d in allowed_diffs:
                    t_len = source_len - d
                    if d > 0 and t_len >= 5:
                        sub_len = t_len - 1
                        if sub_len >= 4:
                            dmap = _get_del1_map(dict_data, t_len)
                            for start in range(source_len - sub_len + 1):
                                sub = s[start:start + sub_len]
                                for i in range(sub_len):
                                    orig = sub[i]
                                    for c in common_chars:
                                        if c != orig:
                                            sw = sub[:i] + c + sub[i + 1:]
                                            if sw in dmap and any(_matches(cand) for cand in dmap[sw]):
                                                return True
                    sub_len_rem = t_len + 1
                    if d > 0 and 5 <= sub_len_rem <= source_len:
                        for start in range(source_len - sub_len_rem + 1):
                            sub = s[start:start + sub_len_rem]
                            for j in range(1, sub_len_rem - 1):
                                rem = sub[:j] + sub[j + 1:]
                                for i in range(len(rem)):
                                    orig = rem[i]
                                    for c in common_chars:
                                        if c != orig and _matches(rem[:i] + c + rem[i + 1:]):
                                            return True
                    if t_len >= 5 or (d == 0 and t_len >= 3):
                        pass
        if target_mp in (3, 'all'):
            seen_smap_cands = set()
            for d in allowed_diffs:
                t_len = source_len - d
                if t_len >= 5 or (d == 0 and t_len >= 3):
                    smap = _get_del1_sorted_map(dict_data, t_len)
                    for start in range(source_len - t_len + 1):
                        sub = w[start:start + t_len]
                        idx_range = range(1, t_len - 1) if d == 0 else range(t_len)
                        for i in idx_range:
                            key = ''.join(sorted(sub[:i] + sub[i + 1:]))
                            cands = smap.get(key)
                            if cands:
                                for cand in cands:
                                    if cand not in seen_smap_cands:
                                        seen_smap_cands.add(cand)
                                        if _matches(cand):
                                            return True
        return False

    if maneuver == 'relocation':
        if target_mp not in (1, 2, 3, 'all'):
            return False
        allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
        for s in dirs:
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len >= 5:
                    for start in range(source_len - sub_len + 1):
                        sub = s[start:start + sub_len]
                        for i in range(sub_len):
                            ch = sub[i]
                            rem = sub[:i] + sub[i + 1:]
                            for j in range(len(rem) + 1):
                                if j != i and j != i - 1 and j != i + 1:
                                    cand = rem[:j] + ch + rem[j:]
                                    if _matches(cand):
                                        return True
        if target_mp in (2, 3, 'all'):
            seen_rel = set()
            for d in allowed_diffs:
                sub_len = source_len - d
                if sub_len >= 5:
                    amap = _get_anagram_map(dict_data, sub_len)
                    for start in range(source_len - sub_len + 1):
                        key = ''.join(sorted(w[start:start + sub_len]))
                        cands = amap.get(key)
                        if cands:
                            for cand in cands:
                                if cand not in seen_rel:
                                    seen_rel.add(cand)
                                    if _matches(cand):
                                        return True
                    if maneuver_count in (None, 1, 2):
                        smap = _get_del1_sorted_map(dict_data, sub_len)
                        for start in range(source_len - sub_len + 1):
                            sub = w[start:start + sub_len]
                            for i in range(sub_len):
                                key = ''.join(sorted(sub[:i] + sub[i + 1:]))
                                cands = smap.get(key)
                                if cands:
                                    for cand in cands:
                                        if cand not in seen_rel:
                                            seen_rel.add(cand)
                                            if _matches(cand):
                                                return True
        return False

    if maneuver == 'insertion':
        if target_mp not in (1, 2, 3, 'all'):
            return False
        allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
        if maneuver_count in (None, 1):
            for s in dirs:
                if target_diff is None or target_diff == 1:
                    for i in range(source_len + 1):
                        for c in common_chars:
                            if _matches(s[:i] + c + s[i:]):
                                return True
                for d in allowed_diffs:
                    sub_len = source_len - 1 - d
                    if sub_len >= 4:
                        for start in range(source_len - sub_len + 1):
                            sub = s[start:start + sub_len]
                            for i in range(len(sub) + 1):
                                for c in common_chars:
                                    if _matches(sub[:i] + c + sub[i:]):
                                        return True
        if target_mp in (2, 3, 'all') and maneuver_count in (None, 2, 3):
            import numpy as np
            w_mask = 0
            for ch in w:
                if 'A' <= ch <= 'Z':
                    w_mask |= (1 << (ord(ch) - ord('A')))
            ins_diffs = []
            if target_mp in (2, 'all') and maneuver_count in (None, 2) and (target_diff is None or target_diff == 2):
                ins_diffs.append(2)
            if target_mp in (3, 'all') and maneuver_count in (None, 3) and (target_diff is None or target_diff == 3):
                ins_diffs.append(3)
            len_cache = dict_data.setdefault('_len_slice_cache', {})
            for ins_d in ins_diffs:
                t_len = source_len + ins_d
                if t_len not in len_cache:
                    mask_len = (dict_lens_int == t_len)
                    t_idxs = np.where(mask_len)[0]
                    len_cache[t_len] = ([word_list[i] for i in t_idxs], dict_masks[mask_len])
                t_words, t_masks = len_cache[t_len]
                hit_idxs = np.where((t_masks & w_mask) == w_mask)[0]
                for hi in hit_idxs:
                    cand = t_words[hi]
                    if any(all(ch in it for ch in s) for s in dirs for it in (iter(cand),)):
                        if _matches(cand):
                            return True
        if target_mp in (2, 3, 'all') and maneuver_count in (None, 1, 2):
            for s in dirs:
                for d in allowed_diffs:
                    if maneuver_count in (None, 1):
                        t_len = source_len - d
                        if t_len >= 5:
                            dmap = _get_del1_map(dict_data, t_len)
                            for start in range(source_len - t_len + 1):
                                sub = s[start:start + t_len]
                                for i in range(1, t_len - 1):
                                    rem = sub[:i] + sub[i + 1:]
                                    if rem in dmap and any(_matches(cand) for cand in dmap[rem]):
                                        return True
                            if target_mp in (3, 'all') and t_len + 1 <= source_len:
                                for start in range(source_len - (t_len + 1) + 1):
                                    sub = s[start:start + t_len + 1]
                                    for i in range(1, t_len):
                                        for j in range(i + 1, t_len):
                                            rem2 = sub[:i] + sub[i + 1:j] + sub[j + 1:]
                                            if rem2 in dmap and any(_matches(cand) for cand in dmap[rem2]):
                                                return True
                    if maneuver_count in (None, 2):
                        t_lens_2 = [source_len + d] if d == 0 else [source_len + d, source_len - d]
                        for t_len2 in t_lens_2:
                            sub_len2 = t_len2 - 2
                            if t_len2 >= 5 and sub_len2 >= 4:
                                d2map = _get_del2_map(dict_data, t_len2)
                                if sub_len2 <= source_len:
                                    for start in range(source_len - sub_len2 + 1):
                                        rem = s[start:start + sub_len2]
                                        if rem in d2map and any(_matches(cand) for cand in d2map[rem]):
                                            return True
                                if target_mp in (3, 'all') and sub_len2 + 1 <= source_len:
                                    for start in range(source_len - (sub_len2 + 1) + 1):
                                        sub = s[start:start + sub_len2 + 1]
                                        for i in range(1, sub_len2):
                                            rem = sub[:i] + sub[i + 1:]
                                            if rem in d2map and any(_matches(cand) for cand in d2map[rem]):
                                                return True
        if target_mp in (2, 3, 'all') and maneuver_count in (None, 1):
            seen_ins = set()
            if target_diff is None or target_diff == 1:
                smap_plus1 = _get_del1_sorted_map(dict_data, source_len + 1)
                cands = smap_plus1.get(''.join(sorted(w)))
                if cands:
                    for cand in cands:
                        if cand not in seen_ins:
                            seen_ins.add(cand)
                            if _matches(cand):
                                return True
            for d in allowed_diffs:
                t_len = source_len - d
                if t_len >= 5:
                    smap = _get_del1_sorted_map(dict_data, t_len)
                    sub_len = t_len - 1
                    if sub_len >= 4:
                        for start in range(source_len - sub_len + 1):
                            cands = smap.get(''.join(sorted(w[start:start + sub_len])))
                            if cands:
                                for cand in cands:
                                    if cand not in seen_ins:
                                        seen_ins.add(cand)
                                        if _matches(cand):
                                            return True
        return False

    if maneuver == 'removal':
        if target_mp not in (1, 2, 3, 'all'):
            return False
        allowed_diffs = [target_diff] if target_diff is not None else [0, 1, 2, 3]
        for s in dirs:
            for d in allowed_diffs:
                if d >= 1:
                    sub_len = source_len - d + 1
                    if 5 <= sub_len <= source_len:
                        for start in range(source_len - sub_len + 1):
                            sub = s[start:start + sub_len]
                            for i in range(1, sub_len - 1):
                                if _matches(sub[:i] + sub[i + 1:]):
                                    return True
        if target_mp in (2, 3, 'all'):
            for s in dirs:
                for d in allowed_diffs:
                    t_len = source_len - d
                    if t_len >= 5:
                        dmap = _get_del1_map(dict_data, t_len)
                        for start in range(source_len - t_len + 1):
                            sub = s[start:start + t_len]
                            for i in range(1, t_len - 1):
                                rem = sub[:i] + sub[i + 1:]
                                if rem in dmap and any(_matches(cand) for cand in dmap[rem]):
                                    return True
                        if target_mp in (3, 'all') and t_len + 1 <= source_len:
                            for start in range(source_len - (t_len + 1) + 1):
                                sub = s[start:start + t_len + 1]
                                for i in range(1, t_len):
                                    for j in range(i + 1, t_len):
                                        rem2 = sub[:i] + sub[i + 1:j] + sub[j + 1:]
                                        if rem2 in dmap and any(_matches(cand) for cand in dmap[rem2]):
                                            return True
                    if d >= 2 and t_len + 2 <= source_len:
                        sub_len2 = t_len + 2
                        for start in range(source_len - sub_len2 + 1):
                            sub = s[start:start + sub_len2]
                            for i in range(1, sub_len2 - 2):
                                for j in range(i + 1, sub_len2 - 1):
                                    if _matches(sub[:i] + sub[i + 1:j] + sub[j + 1:]):
                                        return True
                    if t_len >= 5 and maneuver_count in (None, 1):
                        if d >= 1:
                            amap = _get_anagram_map(dict_data, t_len)
                            sub_len = t_len + 1
                            if sub_len <= source_len:
                                for start in range(source_len - sub_len + 1):
                                    sub = w[start:start + sub_len]
                                    for i in range(1, sub_len - 1):
                                        cands = amap.get(''.join(sorted(sub[:i] + sub[i + 1:])))
                                        if cands and any(_matches(cand) for cand in cands):
                                            return True
                        if target_mp in (3, 'all'):
                            smap = _get_del1_sorted_map(dict_data, t_len)
                            for start in range(source_len - t_len + 1):
                                sub = w[start:start + t_len]
                                for i in range(1, t_len - 1):
                                    cands = smap.get(''.join(sorted(sub[:i] + sub[i + 1:])))
                                    if cands and any(_matches(cand) for cand in cands):
                                        return True
        return False

    return False


@app.route('/api/tools/combo', methods=['POST'])
def tools_combo_check():
    data = request.json or {}
    search_term = data.get('search_term', '').upper().strip()
    dict_name = data.get('dictionary', 'NWL')
    
    if not search_term or len(search_term) < 3 or len(search_term) > 10:
        if not search_term:
             return jsonify({'error': 'No search term provided'}), 400
        pass 
        
    result_payload, status_code = get_combo_payload_for_word(search_term, dict_name)
    if status_code != 200:
        return jsonify(result_payload), status_code
    return jsonify(result_payload)


@app.route('/api/tools/combo/explorer', methods=['POST'])
def tools_combo_explorer():
    data = request.json or {}
    dict_name = data.get('dictionary', 'CSW')
    try:
        length = int(data.get('length', 7))
    except (ValueError, TypeError):
        length = 7
    mp_raw = str(data.get('mp', '0')).strip().lower()
    if mp_raw in ('all', '*'):
        target_mp = 'all'
    else:
        try:
            target_mp = int(mp_raw)
        except (ValueError, TypeError):
            target_mp = 0
    direction = str(data.get('direction', 'both')).lower().strip()
    if direction not in ('forwards', 'backwards', 'both'):
        direction = 'both'
    diff_val = str(data.get('difference', 'all')).strip().lower()
    target_diff = int(diff_val) if diff_val in ('0', '1', '2', '3') else None
    maneuver = str(data.get('maneuver', 'all')).strip().lower()
    if maneuver not in ('all', 'switch_adjacent', 'switch_replace', 'relocation', 'insertion', 'removal', 'already_present'):
        maneuver = 'all'
    mc_raw = str(data.get('maneuver_count', 'all')).strip().lower()
    maneuver_count = int(mc_raw) if (maneuver not in ('all', 'already_present') and mc_raw in ('1', '2', '3')) else None
    random_order = bool(data.get('random', False))
    selected_word = data.get('word', '').upper().strip()

    if dict_name == 'words_to_work_on':
        base_dict_name = 'CSW'
        dict_data = load_tools_dictionary(base_dict_name)
    else:
        base_dict_name = dict_name
        dict_data = load_tools_dictionary(dict_name)

    if not dict_data:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404

    # 1. If a word is selected, return its matching words at target_mp
    if selected_word:
        combo_res, status_code = get_combo_payload_for_word(selected_word, base_dict_name)
        if status_code != 200:
            return jsonify(combo_res), status_code
        if target_mp == 'all':
            mp_matches = []
            for g_mp in (0, 1, 2, 3):
                words_in_g = combo_res.get('mp_groups', {}).get(str(g_mp), []) or combo_res.get('mp_groups', {}).get(g_mp, [])
                for m in words_in_g:
                    if m not in mp_matches and len(m) != 4:
                        mp_matches.append(m)
        else:
            mp_matches = combo_res.get('mp_groups', {}).get(str(target_mp), []) or combo_res.get('mp_groups', {}).get(target_mp, [])
        matches_list = [m for m in mp_matches if len(m) != 4]

        # Filter matches by difference if specified
        if target_diff is not None:
            matches_list = [m for m in matches_list if abs(len(selected_word) - len(m)) == target_diff]

        # Filter matches by direction (forwards, backwards, both)
        if direction == 'forwards':
            if target_mp == 'all':
                matches_list = [m for m in matches_list if calculate_morpheme_metric(selected_word, m, 3)[0] <= 3]
            else:
                matches_list = [m for m in matches_list if calculate_morpheme_metric(selected_word, m, target_mp)[0] == target_mp]
        elif direction == 'backwards':
            if target_mp == 'all':
                matches_list = [m for m in matches_list if calculate_morpheme_metric(selected_word, m[::-1], 3)[0] <= 3]
            else:
                matches_list = [m for m in matches_list if calculate_morpheme_metric(selected_word, m[::-1], target_mp)[0] == target_mp]

        # Filter matches by maneuver if specified
        if maneuver != 'all':
            if maneuver_count is not None:
                matches_list = [m for m in matches_list if maneuver_count in classify_combo_maneuvers(selected_word, m, direction, target_mp=target_mp, return_counts=True).get(maneuver, ())]
            else:
                matches_list = [m for m in matches_list if maneuver in classify_combo_maneuvers(selected_word, m, direction, target_mp=target_mp)]
            if maneuver == 'already_present':
                matches_list = [m for m in matches_list if not is_already_present_excluded(selected_word, m)]

        if not random_order:
            matches_list.sort(key=lambda w: (abs(len(selected_word) - len(w)), -len(w), w))
        else:
            import random
            by_diff_len = {}
            for m in matches_list:
                key = (abs(len(selected_word) - len(m)), len(m))
                by_diff_len.setdefault(key, []).append(m)
            sorted_keys = sorted(by_diff_len.keys(), key=lambda k: (k[0], -k[1]))
            new_matches = []
            for k in sorted_keys:
                sub = by_diff_len[k]
                random.shuffle(sub)
                new_matches.extend(sub)
            matches_list = new_matches
        return jsonify({
            'word': selected_word,
            'length': len(selected_word),
            'mp': target_mp,
            'difference': diff_val if target_diff is not None else 'all',
            'direction': direction,
            'dictionary': dict_name,
            'matches': matches_list,
            'count': len(matches_list)
        })

    # 2. Return list of input words of that length that actually have >= 1 match at target_mp
    if dict_name == 'words_to_work_on':
        import numpy as np
        raw_custom = data.get('custom_words', [])
        custom_words = [w.strip().upper() for w in raw_custom if isinstance(w, str) and w.strip()]
        words_of_len = [w for w in set(custom_words) if len(w) == length]
        verified_words = []
        c_engine = _init_c_morpheme_metric()
        word_list = dict_data['words']
        dict_matrix = dict_data['matrix']
        dict_lens = dict_data['lens']
        dict_masks = dict_data['masks']
        dict_lens_int = dict_lens.astype(np.int16)

        for w in sorted(words_of_len):
            if check_word_has_maneuver(w, maneuver, target_mp, dict_data, c_engine, dict_matrix, dict_lens_int, dict_masks, word_list, direction, base_dict_name, target_diff=target_diff, maneuver_count=maneuver_count):
                verified_words.append(w)
        input_words = verified_words
    else:
        cache_key = (dict_name, length, target_mp, direction, target_diff, maneuver, maneuver_count)
        disk_cache_dir = '/tmp/morpheme_combo_explorer_cache'
        disk_cache_file = os.path.join(
            disk_cache_dir,
            f"v4_{dict_name}_{len(dict_data['words'])}_{length}_{target_mp}_{direction}_{target_diff}_{maneuver}_{maneuver_count}.json"
        )
        if cache_key in COMBO_EXPLORER_CACHE:
            input_words = COMBO_EXPLORER_CACHE[cache_key]
        elif os.path.exists(disk_cache_file):
            try:
                with open(disk_cache_file, 'r', encoding='utf-8') as f:
                    input_words = json.load(f)
                COMBO_EXPLORER_CACHE[cache_key] = input_words
            except Exception:
                input_words = None
        else:
            input_words = None

        if input_words is None:
            import numpy as np
            words_of_len = [w for w in dict_data['words'] if len(w) == length]
            verified_words = []
            c_engine = _init_c_morpheme_metric()
            word_list = dict_data['words']
            dict_matrix = dict_data['matrix']
            dict_lens = dict_data['lens']
            dict_masks = dict_data['masks']
            dict_lens_int = dict_lens.astype(np.int16)

            for w in words_of_len:
                if check_word_has_maneuver(w, maneuver, target_mp, dict_data, c_engine, dict_matrix, dict_lens_int, dict_masks, word_list, direction, base_dict_name, target_diff=target_diff, maneuver_count=maneuver_count):
                    verified_words.append(w)
                    
            COMBO_EXPLORER_CACHE[cache_key] = verified_words
            input_words = verified_words
            try:
                os.makedirs(disk_cache_dir, exist_ok=True)
                with open(disk_cache_file, 'w', encoding='utf-8') as f:
                    json.dump(verified_words, f)
            except Exception:
                pass

    res_words = list(input_words)
    if random_order:
        import random
        random.shuffle(res_words)

    return jsonify({
        'length': length,
        'mp': target_mp,
        'difference': diff_val if target_diff is not None else 'all',
        'direction': direction,
        'dictionary': dict_name,
        'words': res_words,
        'count': len(res_words)
    })


def _explain_directed_pair(source, target, exact_mp=None, maneuver='all', maneuver_count=None):
    """Return (mp_cost, summary_str) for directed pair source -> target, or None if no match."""
    if not source or not target:
        return None
    if target in source:
        if exact_mp is not None and exact_mp != 0:
            return None
        if maneuver not in ('all', 'already_present'):
            return None
        return 0, f"'{target}' is already present in '{source}' (0 MP)"

    limit = exact_mp if isinstance(exact_mp, int) else 3
    s_len, t_len = len(source), len(target)
    char_to_s_indices = {}
    for idx, ch in enumerate(source):
        char_to_s_indices.setdefault(ch, []).append(idx)

    best_mp = limit + 1
    best_ops = []

    def backtrack(t_idx, used_mask, m_len, min_s, max_s, tails, pairs):
        nonlocal best_mp, best_ops
        if (t_idx - m_len) > best_mp:
            return
        if m_len > 0:
            rel = m_len - len(tails)
            pdel = (max_s - min_s + 1) - m_len
            if rel + pdel + (t_idx - m_len) > best_mp:
                return
        if t_idx == t_len:
            if m_len > 0:
                rel = m_len - len(tails)
                pdel = (max_s - min_s + 1) - m_len
                ins = t_len - m_len
                cost = rel + pdel + ins
                if cost < best_mp:
                    best_mp = cost
                    best_ops = [(rel, pdel, ins, pairs)]
                elif cost == best_mp:
                    best_ops.append((rel, pdel, ins, pairs))
            return
        ch = target[t_idx]
        if ch in char_to_s_indices:
            for s_idx in char_to_s_indices[ch]:
                if not (used_mask & (1 << s_idx)):
                    idx_b = bisect.bisect_left(tails, s_idx)
                    new_tails = tails + (s_idx,) if idx_b == len(tails) else tails[:idx_b] + (s_idx,) + tails[idx_b+1:]
                    new_min = s_idx if m_len == 0 else (min_s if min_s < s_idx else s_idx)
                    new_max = s_idx if m_len == 0 else (max_s if max_s > s_idx else s_idx)
                    backtrack(t_idx + 1, used_mask | (1 << s_idx), m_len + 1, new_min, new_max, new_tails, pairs + ((s_idx, t_idx),))
        backtrack(t_idx + 1, used_mask, m_len, min_s, max_s, tails, pairs)

    backtrack(0, 0, 0, 99, -1, (), ())
    if best_mp > limit or (exact_mp is not None and best_mp != exact_mp) or not best_ops:
        return None

    for rel, pdel, ins, pairs in best_ops:
        matched_s = {s for s, _ in pairs}
        matched_t = {t for _, t in pairs}
        min_s = min(matched_s)
        max_s = max(matched_s)

        adj_pairs = []
        for k in range(len(pairs) - 1):
            s_a, t_a = pairs[k]
            s_b, t_b = pairs[k + 1]
            if t_b == t_a + 1 and s_a == s_b + 1:
                adj_pairs.append(f"{source[s_b]}↔{source[s_a]}")
        adj_swaps = len(adj_pairs)
        non_adj_rel = max(0, rel - adj_swaps)

        rep_pairs = []
        rep_mp = 0
        grouped_switch_descs = []
        grouped_rem_s = set()
        grouped_ins_t = set()
        if best_mp == 1 and s_len == t_len and ((pairs[0] == (1, 1) and min_s == 1) or (pairs[-1] == (s_len - 2, t_len - 2) and max_s == s_len - 2)):
            idx_r = 0 if min_s == 1 else s_len - 1
            rep_pairs.append(f"{source[idx_r]}→{target[idx_r]}")
            rep_mp = 1
        else:
            for k in range(len(pairs) - 1):
                s_a, t_a = pairs[k]
                s_b, t_b = pairs[k + 1]
                if s_b - s_a > 1 and t_b - t_a > 1:
                    s_gap_idxs = [s for s in range(s_a + 1, s_b) if s not in matched_s]
                    t_gap_idxs = [t for t in range(t_a + 1, t_b) if t not in matched_t]
                    if s_gap_idxs and t_gap_idxs:
                        s_gaps_str = ''.join(source[s] for s in s_gap_idxs)
                        t_gaps_str = ''.join(target[t] for t in t_gap_idxs)
                        rep_pairs.append(f"{s_gaps_str}→{t_gaps_str}")
                        rep_mp += 2
                        grouped_rem_s.update(s_gap_idxs)
                        grouped_ins_t.update(t_gap_idxs)
                        grouped_switch_descs.append(f"letter switch {s_gaps_str}→{t_gaps_str} (remove {s_gaps_str}, insert {t_gaps_str})")

        op_counts = {}
        if ins > 0:
            op_counts['insertion'] = ins
        if pdel > 0:
            op_counts['removal'] = pdel
        if adj_swaps > 0:
            op_counts['switch_adjacent'] = adj_swaps
        if non_adj_rel > 0 and not (rel == 1 and pdel == 0 and ins == 0 and adj_swaps > 0):
            op_counts['relocation'] = non_adj_rel
        if rep_mp > 0:
            op_counts['switch_replace'] = rep_mp

        if maneuver != 'all':
            if maneuver not in op_counts:
                continue
            if maneuver_count is not None and op_counts[maneuver] != maneuver_count:
                continue

        parts = []
        if grouped_switch_descs:
            parts.extend(grouped_switch_descs)
        rem_ins_letters = [target[t] for t in range(t_len) if t not in matched_t and t not in grouped_ins_t]
        if rem_ins_letters:
            n_ins = len(rem_ins_letters)
            parts.append(f"{n_ins} insertion{'s' if n_ins != 1 else ''} ({', '.join(rem_ins_letters)})")
        rem_del_letters = [source[s] for s in range(min_s, max_s + 1) if s not in matched_s and s not in grouped_rem_s]
        if rem_del_letters:
            n_del = len(rem_del_letters)
            parts.append(f"{n_del} removal{'s' if n_del != 1 else ''} ({', '.join(rem_del_letters)})")
        if adj_swaps > 0:
            parts.append(f"{adj_swaps} adjacent switch{'es' if adj_swaps != 1 else ''} ({', '.join(adj_pairs)})")
        if non_adj_rel > 0:
            s_seq = [s for s, _ in pairs]
            n_seq = len(s_seq)
            dp = [1] * n_seq
            prev = [-1] * n_seq
            for idx_i in range(n_seq):
                for idx_j in range(idx_i):
                    if s_seq[idx_j] < s_seq[idx_i] and dp[idx_j] + 1 > dp[idx_i]:
                        dp[idx_i] = dp[idx_j] + 1
                        prev[idx_i] = idx_j
            lis_idx = set()
            if n_seq > 0:
                cur = max(range(n_seq), key=lambda k: dp[k])
                while cur != -1:
                    lis_idx.add(s_seq[cur])
                    cur = prev[cur]
            adj_s_set = set()
            for k in range(len(pairs) - 1):
                s_a, t_a = pairs[k]
                s_b, t_b = pairs[k + 1]
                if t_b == t_a + 1 and s_a == s_b + 1:
                    adj_s_set.add(s_a)
                    adj_s_set.add(s_b)
            rel_letters = [source[s] for s in s_seq if s not in lis_idx and s not in adj_s_set]
            if rel_letters:
                parts.append(f"{non_adj_rel} relocation{'s' if non_adj_rel != 1 else ''} ({', '.join(rel_letters)})")
            else:
                parts.append(f"{non_adj_rel} relocation{'s' if non_adj_rel != 1 else ''}")
        dropped_ext = [source[s] for s in range(s_len) if (s < min_s or s > max_s) and s not in matched_s]
        if dropped_ext:
            parts.append(f"drop extremity {''.join(dropped_ext)}")

        summary = ', '.join(parts) if parts else f"{best_mp} MP"
        return best_mp, summary
    return None


@app.route('/api/tools/combo/explain', methods=['POST'])
def combo_explorer_explain():
    data = request.json or {}
    source = str(data.get('word', '')).strip().upper()
    target = str(data.get('match', '')).strip().upper()
    direction = str(data.get('direction', 'both')).strip().lower()
    mp_raw = str(data.get('mp', 'all')).strip().lower()
    exact_mp = int(mp_raw) if mp_raw in ('0', '1', '2', '3') else None
    maneuver = str(data.get('maneuver', 'all')).strip().lower()
    mc_raw = str(data.get('maneuver_count', 'all')).strip().lower()
    maneuver_count = int(mc_raw) if (maneuver not in ('all', 'already_present') and mc_raw in ('1', '2', '3')) else None

    if not source or not target:
        return jsonify({'error': 'Missing word or match'}), 400

    diff_val = abs(len(source) - len(target))
    res_dir = None
    res_info = None
    if direction in ('forwards', 'both'):
        res_info = _explain_directed_pair(source, target, exact_mp=exact_mp, maneuver=maneuver, maneuver_count=maneuver_count)
        if res_info:
            res_dir = 'Forwards'
    if not res_info and direction in ('backwards', 'both'):
        res_info = _explain_directed_pair(source, target[::-1], exact_mp=exact_mp, maneuver=maneuver, maneuver_count=maneuver_count)
        if res_info:
            res_dir = 'Backwards'

    if not res_info:
        return jsonify({'explanation': f"{source} → {target}: Diff {diff_val}."})

    mp_cost, summary = res_info
    return jsonify({
        'word': source,
        'match': target,
        'mp': mp_cost,
        'difference': diff_val,
        'direction': res_dir,
        'explanation': f"{mp_cost} MP, Diff {diff_val}, {res_dir}: {summary}."
    })


LISTS_CACHE = {}

@app.route('/api/tools/lists', methods=['GET'])
def tools_get_lists():
    """Returns the 5 specific word lists for the Lists tool with optional filtering."""
    try:
        # Get Filter Params
        length_filter = request.args.get('length')
        start_filter = request.args.get('starts_with')
        contains_filter = request.args.get('contains')
        list_type = request.args.get('list_type', 'all').lower()
        no_limit = request.args.get('no_limit', 'false').lower() == 'true'
        order_filter = request.args.get('order', 'alphabetical').lower()

        # Check cache first (only for deterministic alphabetical order)
        cache_key = f"endpoint_{list_type}_{length_filter}_{start_filter}_{contains_filter}_{no_limit}_{order_filter}_{bool(getattr(word_validator, 'use_offensive_words', False))}"
        if order_filter != 'random' and cache_key in LISTS_CACHE:
            cached_val = LISTS_CACHE[cache_key]
            if isinstance(cached_val, (str, bytes)):
                return Response(cached_val, mimetype='application/json')
            return jsonify(cached_val)
        
        # Convert length to int if provided and not "all"
        target_len = None
        if length_filter and length_filter.lower() != 'all':
            try:
                target_len = int(length_filter)
            except ValueError:
                pass
        
        # Normalize start / contains letter filters
        start_char = None
        if start_filter and start_filter.lower() not in ('all', 'any'):
            start_char = start_filter.upper().strip()
            if not start_char: start_char = None

        contains_char = None
        if contains_filter and contains_filter.lower() not in ('all', 'any'):
            contains_char = contains_filter.upper().strip()
            if not contains_char: contains_char = None

        def matches_letter_filter(w):
            if start_char is not None and not w.startswith(start_char):
                return False
            if contains_char is not None and contains_char not in w:
                return False
            return True

        base_dir = os.path.dirname(__file__)
        dict_dir = os.path.join(base_dir, 'dictionaries')
        
        # Make sure CSW is loaded if we need it
        if list_type in ['all', 'csw', 'csw_only', 'csw_likelihood', 'csw_only_likelihood', 'all_likelihood', 'new_csw', 'all_words']:
            word_validator.ensure_csw_loaded()
        
        # --- Logic: In-Memory Set Fetching and Filtering ---
        def get_source_set(dict_type):
            if target_len is not None and target_len >= 16:
                base_set = word_validator.long_words
            else:
                if dict_type == 'NWL':
                    base_set = word_validator.nwl_words
                elif dict_type == 'CSW':
                    base_set = word_validator.csw_words
                elif dict_type == 'uniqueNWL':
                    base_set = word_validator.unique_nwl_words
                elif dict_type == 'new_NWL':
                    if 'new_NWL' not in LISTS_CACHE:
                        path = os.path.join(dict_dir, 'new_NWL.txt')
                        if os.path.exists(path):
                            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                                LISTS_CACHE['new_NWL'] = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}
                        else:
                            LISTS_CACHE['new_NWL'] = set()
                    base_set = LISTS_CACHE['new_NWL']
                elif dict_type == 'new_CSW':
                    if 'new_CSW' not in LISTS_CACHE:
                        path = os.path.join(dict_dir, 'new_CSW.txt')
                        if os.path.exists(path):
                            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                                LISTS_CACHE['new_CSW'] = {line.strip().split()[0].upper() for line in f if line.strip() and not line.strip().startswith('#')}
                        else:
                            LISTS_CACHE['new_CSW'] = set()
                    base_set = LISTS_CACHE['new_CSW']
                else:
                    base_set = set()
            
            # Filter the base_set in-memory
            if target_len is None and start_char is None and contains_char is None:
                return {w for w in base_set if len(w) < 16}

            filtered = set()
            for w in base_set:
                if (target_len is None or target_len < 16) and len(w) >= 16:
                    continue
                if target_len is not None and len(w) != target_len:
                    continue
                if not matches_letter_filter(w):
                    continue
                filtered.add(w)
            return filtered

        # Conditional fetching based on list_type
        response = {
            'nwl': [], 'csw': [], 'csw_only': [],
            'nwl_likelihood': [], 'csw_likelihood': [], 'csw_only_likelihood': [],
            'added_likelihood': [], 'all_likelihood': [], 'likelihood': [],
            'uniques': [], 'added': [], 'new_added': [],
            'new_nwl': [], 'new_csw': [], 'all_new': [], 'all_words': [], 'is_truncated': False
        }

        def cap_list(lst):
            if no_limit:
                return lst  # Return full list when explicitly requested
            if len(lst) > 10000:
                response['is_truncated'] = True
                return lst[:10000]
            return lst

        import random
        def order_list(lst):
            res = list(lst)
            if order_filter == 'random':
                random.shuffle(res)
                return cap_list(res)
            elif order_filter == 'likelihood':
                scored = []
                for item in res:
                    if isinstance(item, dict) and 'word' in item:
                        entry = dict(item)
                        entry['score'] = calculate_scrabble_likelihood(item['word'])
                        scored.append(entry)
                    else:
                        scored.append({'score': calculate_scrabble_likelihood(item), 'word': item})
                scored.sort(key=lambda x: (-x['score'], x['word']))
                return cap_list(scored)
            else:
                if res and isinstance(res[0], dict) and 'word' in res[0]:
                    return cap_list(sorted(res, key=lambda x: x['word']))
                return cap_list(sorted(res))

        def parse_date_tuple(d_str):
            try:
                parts = d_str.strip().split('/')
                if len(parts) == 3:
                    return (int(parts[2]), int(parts[1]), int(parts[0]))
                parts = d_str.strip().split('-')
                if len(parts) == 3:
                    return (int(parts[0]), int(parts[1]), int(parts[2]))
            except Exception:
                pass
            return (0, 0, 0)

        def order_new_words_list(lst, preserve_within_date=False):
            if not lst:
                return []
            if order_filter == 'likelihood':
                scored = []
                for it in lst:
                    if isinstance(it, dict) and 'word' in it:
                        entry = dict(it)
                        entry['score'] = calculate_scrabble_likelihood(it['word'])
                        scored.append(entry)
                    else:
                        scored.append({'score': calculate_scrabble_likelihood(it), 'word': it})
                scored.sort(key=lambda x: (-x['score'], x['word']))
                return cap_list(scored)
            by_date = {}
            for it in lst:
                d = it.get('date', '') if isinstance(it, dict) else ''
                if d not in by_date:
                    by_date[d] = []
                by_date[d].append(it)

            sorted_dates = sorted(by_date.keys(), key=parse_date_tuple, reverse=True)

            res = []
            for d in sorted_dates:
                group = list(by_date[d])
                if order_filter == 'random':
                    random.shuffle(group)
                elif not preserve_within_date:
                    group.sort(key=lambda x: x.get('word', '') if isinstance(x, dict) else str(x))
                res.extend(group)
            return cap_list(res)

        scrabble_freq = {
            'A': 9, 'B': 2, 'C': 2, 'D': 4, 'E': 12, 'F': 2, 'G': 3, 'H': 2, 'I': 9,
            'J': 1, 'K': 1, 'L': 4, 'M': 2, 'N': 6, 'O': 8, 'P': 2, 'Q': 1, 'R': 6,
            'S': 4, 'T': 6, 'U': 4, 'V': 2, 'W': 2, 'X': 1, 'Y': 2, 'Z': 1
        }
        def calculate_scrabble_likelihood(word):
            letter_counts = {}
            total = 0
            for ch in word:
                base = scrabble_freq.get(ch, 0)
                seen = letter_counts.get(ch, 0)
                total += max(0, base - seen)
                letter_counts[ch] = seen + 1
            return total

        def build_likelihood_list(word_iterable):
            res = []
            for w in word_iterable:
                score = calculate_scrabble_likelihood(w)
                res.append({'score': score, 'word': w})
            res.sort(key=lambda x: (-x['score'], x['word']))
            return cap_list(res)

        if list_type in ['all', 'nwl', 'csw_only', 'nwl_likelihood', 'csw_only_likelihood', 'all_likelihood', 'likelihood']:
            nwl_set = get_source_set('NWL')
            if list_type in ['all', 'nwl']: response['nwl'] = order_list(nwl_set)

        if list_type in ['all', 'csw', 'csw_only', 'csw_likelihood', 'csw_only_likelihood', 'all_likelihood']:
            csw_set = get_source_set('CSW')
            if list_type in ['all', 'csw']: response['csw'] = order_list(csw_set)

        if list_type in ['all', 'csw_only', 'csw_only_likelihood']:
            if 'nwl_set' not in locals(): nwl_set = get_source_set('NWL')
            if 'csw_set' not in locals(): csw_set = get_source_set('CSW')
            csw_only_set = csw_set - nwl_set
            if list_type in ['all', 'csw_only']: response['csw_only'] = order_list(csw_only_set)

        if list_type in ['all', 'nwl_likelihood', 'likelihood']:
            if 'nwl_set' not in locals(): nwl_set = get_source_set('NWL')
            nwl_like = build_likelihood_list(nwl_set)
            response['nwl_likelihood'] = nwl_like
            response['likelihood'] = nwl_like  # backward compat

        if list_type in ['all', 'csw_likelihood']:
            if 'csw_set' not in locals(): csw_set = get_source_set('CSW')
            response['csw_likelihood'] = build_likelihood_list(csw_set)

        if list_type in ['all', 'csw_only_likelihood']:
            if 'csw_only_set' not in locals():
                if 'nwl_set' not in locals(): nwl_set = get_source_set('NWL')
                if 'csw_set' not in locals(): csw_set = get_source_set('CSW')
                csw_only_set = csw_set - nwl_set
            response['csw_only_likelihood'] = build_likelihood_list(csw_only_set)

        if list_type in ['all', 'added', 'added_likelihood', 'all_likelihood', 'all_words']:
            # Added Words: Use preloaded in-memory list (file order has newest words first)
            raw_lines = getattr(word_validator, 'added_words_list', [])
            unique_added = []
            seen_added = set()
            for w in raw_lines:
                # Filter by length and start/contains char if provided
                if target_len is not None and len(w) != target_len: continue
                if not matches_letter_filter(w): continue
                if w not in seen_added:
                    seen_added.add(w)
                    unique_added.append(w)

            if list_type in ['all', 'added']:
                response['added'] = order_list(unique_added)

            if list_type in ['all', 'added_likelihood']:
                # Deduplicate before scoring
                response['added_likelihood'] = build_likelihood_list(seen_added)

        if list_type in ['all', 'all_likelihood', 'all_words']:
            # ALL: NWL union CSW union Added Words, deduplicated and sorted alphabetically
            if 'nwl_set' not in locals(): nwl_set = get_source_set('NWL')
            if 'csw_set' not in locals(): csw_set = get_source_set('CSW')
            all_set = nwl_set | csw_set
            # Include Added Words (filtered by length/start if applicable)
            if 'unique_added' not in locals():
                raw_lines = getattr(word_validator, 'added_words_list', [])
                unique_added = [
                    w for w in raw_lines
                    if (target_len is None or len(w) == target_len) and
                       matches_letter_filter(w)
                ]
            all_set.update(unique_added)
            if list_type in ['all', 'all_words']:
                response['all_words'] = order_list(all_set)
            if list_type in ['all', 'all_likelihood']:
                response['all_likelihood'] = build_likelihood_list(all_set)

        if list_type in ['all', 'uniques']:
            response['uniques'] = order_list(get_source_set('uniqueNWL'))

        if list_type in ['all', 'new_added']:
            path = os.path.join(dict_dir, 'added_words_dates.txt')
            items = load_word_date_pairs(path, default_fallback_date=get_default_added_word_date())
            filtered = [
                it for it in items
                if (target_len is None or len(it['word']) == target_len) and
                   matches_letter_filter(it['word'])
            ]
            response['new_added'] = order_new_words_list(filtered, preserve_within_date=True)

        if list_type in ['all', 'new_nwl']:
            path = os.path.join(dict_dir, 'new_NWL.txt')
            items = load_word_date_pairs(path, default_fallback_date='22/05/2026')
            filtered = [
                it for it in items
                if (target_len is None or len(it['word']) == target_len) and
                   matches_letter_filter(it['word'])
            ]
            response['new_nwl'] = order_new_words_list(filtered)

        if list_type in ['all', 'new_csw']:
            path = os.path.join(dict_dir, 'new_CSW.txt')
            items = load_word_date_pairs(path, default_fallback_date='21/05/2026')
            filtered = [
                it for it in items
                if (target_len is None or len(it['word']) == target_len) and
                   matches_letter_filter(it['word'])
            ]
            response['new_csw'] = order_new_words_list(filtered)

        if list_type in ['all', 'all_new']:
            new_all_items = []
            seen_all_new = set()
            # 1. new_nwl
            path_nwl = os.path.join(dict_dir, 'new_NWL.txt')
            for it in load_word_date_pairs(path_nwl, default_fallback_date='22/05/2026'):
                w = it['word']
                if (target_len is None or len(w) == target_len) and matches_letter_filter(w):
                    if w not in seen_all_new:
                        seen_all_new.add(w)
                        new_all_items.append(it)
            # 2. new_csw
            path_csw = os.path.join(dict_dir, 'new_CSW.txt')
            for it in load_word_date_pairs(path_csw, default_fallback_date='21/05/2026'):
                w = it['word']
                if (target_len is None or len(w) == target_len) and matches_letter_filter(w):
                    if w not in seen_all_new:
                        seen_all_new.add(w)
                        new_all_items.append(it)
            # 3. new_added
            path_aw_dates = os.path.join(dict_dir, 'added_words_dates.txt')
            for it in load_word_date_pairs(path_aw_dates, default_fallback_date=get_default_added_word_date()):
                w = it['word']
                if (target_len is None or len(w) == target_len) and matches_letter_filter(w):
                    if w not in seen_all_new:
                        seen_all_new.add(w)
                        new_all_items.append(it)
            response['all_new'] = order_new_words_list(new_all_items, preserve_within_date=True)

        if not getattr(word_validator, 'use_offensive_words', False):
            off_set = getattr(word_validator, 'offensive_words', set())
            for k in response:
                if isinstance(response[k], list) and response[k]:
                    if isinstance(response[k][0], dict) and 'word' in response[k][0]:
                        response[k] = [it for it in response[k] if it.get('word') not in off_set]
                    else:
                        response[k] = [it for it in response[k] if it not in off_set]

        # Cache response (only for deterministic alphabetical order)
        if order_filter != 'random':
            if no_limit:
                cached_json = json.dumps(response)
                LISTS_CACHE[cache_key] = cached_json
                return Response(cached_json, mimetype='application/json')
            else:
                LISTS_CACHE[cache_key] = response
                return jsonify(response)
        else:
            if no_limit:
                return Response(json.dumps(response), mimetype='application/json')
            return jsonify(response)

    except Exception as e:
        print(f"Error fetching lists: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/tools/sequence', methods=['POST'])
def tools_sequence_search():
    """Handles Sequence Search: Starts/Ends With, Contains (Fwd/Rev)."""
    data = request.json or {}
    sequence = data.get('sequence', '').upper().strip()
    mode = data.get('mode', 'contains') # starts, ends, contains
    length_filter = data.get('length', 'all')
    dict_name = data.get('dictionary', 'NWL')
    
    if not sequence:
        return jsonify({'error': 'No sequence provided'}), 400
        
    # Parse Length
    target_len = None
    if length_filter and str(length_filter).lower() != 'all':
        try:
            target_len = int(length_filter)
        except (ValueError, TypeError):
            pass
            
    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    results = []
    seq_rev = sequence[::-1]
    is_palindrome = (sequence == seq_rev)
    word_list = dictionary['words']
    lens = dictionary['lens']
    
    if mode == 'starts':
        for i, word in enumerate(word_list):
            if target_len is not None and lens[i] != target_len:
                continue
            if word.startswith(sequence):
                results.append(word)
    elif mode == 'ends':
        for i, word in enumerate(word_list):
            if target_len is not None and lens[i] != target_len:
                continue
            if word.endswith(sequence):
                results.append(word)
    elif mode == 'contains':
        if is_palindrome:
            for i, word in enumerate(word_list):
                if target_len is not None and lens[i] != target_len:
                    continue
                if sequence in word:
                    results.append(word)
        else:
            for i, word in enumerate(word_list):
                if target_len is not None and lens[i] != target_len:
                    continue
                if sequence in word or seq_rev in word:
                    results.append(word)
    else:
        for i, word in enumerate(word_list):
            if target_len is not None and lens[i] != target_len:
                continue
            if sequence in word:
                results.append(word)
            
    results.sort(key=lambda x: (len(x), x))
    
    return jsonify({
        'results': results,
        'count': len(results)
    })

@app.route('/api/tools/subanagrams', methods=['POST'])
def tools_subanagrams():
    data = request.json or {}
    raw_input = data.get('input', '')
    dict_name = data.get('dictionary', 'NWL')
    try:
        min_len = int(data.get('min_length', 3))
    except (ValueError, TypeError):
        min_len = 3
    
    clean_input = re.sub(r'[^A-Z*]', '', raw_input.upper())
    if not clean_input:
        return jsonify({'error': 'No letters provided'}), 400
    wildcards = clean_input.count('*')
    if wildcards > 2:
        return jsonify({'error': 'You can use at most 2 "*" wildcards.'}), 400
    letter_chars = [c for c in clean_input if c != '*']

    if dict_name == 'words_to_work_on':
        raw_custom = data.get('custom_words', [])
        custom_words = sorted(list(set(w.strip().upper() for w in raw_custom if isinstance(w, str) and w.strip())))
        if not custom_words:
            return jsonify({'error': 'Your "Words to Work on" list is empty. Add words to your list first!'}), 400
        from collections import Counter, defaultdict
        input_counter = Counter(letter_chars)
        input_len = len(clean_input)
        results = []
        for word in custom_words:
            if len(word) < min_len or len(word) > input_len:
                continue
            word_counter = Counter(word)
            deficit = 0
            for ch, count in word_counter.items():
                avail = input_counter[ch]
                if count > avail:
                    deficit += count - avail
                    if deficit > wildcards:
                        break
            if deficit <= wildcards:
                results.append(word)
        results.sort(key=lambda x: (-len(x), x))
        return jsonify({
            'letters': clean_input,
            'results': results,
            'count': len(results)
        })
        
    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    from collections import Counter, defaultdict
    input_counter = Counter(letter_chars)
    input_len = len(clean_input)
    
    input_mask = 0
    for char in letter_chars:
        if 'A' <= char <= 'Z':
            input_mask |= (1 << (ord(char) - ord('A')))
    input_inv_mask = (~input_mask) & 0xFFFFFFFF
            
    word_list = dictionary['words']
    masks = dictionary['masks']
    lens = dictionary['lens']
    
    results = []
    for i in range(len(word_list)):
        if lens[i] < min_len or lens[i] > input_len:
            continue
        if wildcards == 0 and (masks[i] & input_inv_mask) != 0:
            continue
            
        word = word_list[i]
        word_counter = Counter(word)
        deficit = 0
        for char, count in word_counter.items():
            avail = input_counter[char]
            if count > avail:
                deficit += count - avail
                if deficit > wildcards:
                    break
        
        if deficit <= wildcards:
            results.append(word)
            
    # Sort by length (descending) then alphabetically
    results.sort(key=lambda x: (-len(x), x))
    
    return jsonify({
        'letters': clean_input,
        'results': results,
        'count': len(results)
    })

@app.route('/api/tools/subanagrams/random', methods=['GET', 'POST'])
def tools_subanagrams_random():
    import random
    if request.method == 'POST':
        data = request.json or {}
        dict_name = data.get('dictionary', 'CSW')
        must_have = (data.get('must_have') or '').upper().strip()
        try:
            target_len = int(data.get('length', 8))
        except (ValueError, TypeError):
            target_len = 8
        try:
            min_len = int(data.get('min_length', 3))
        except (ValueError, TypeError):
            min_len = 3
        mode = data.get('mode', 'word')
        custom_words = data.get('custom_words', [])
    else:
        dict_name = request.args.get('dictionary', 'CSW')
        must_have = (request.args.get('must_have') or '').upper().strip()
        try:
            target_len = int(request.args.get('length', 8))
        except (ValueError, TypeError):
            target_len = 8
        try:
            min_len = int(request.args.get('min_length', 3))
        except (ValueError, TypeError):
            min_len = 3
        mode = request.args.get('mode', 'word')
        custom_words = []

    if dict_name == 'words_to_work_on':
        custom_words = sorted(list(set(w.strip().upper() for w in custom_words if isinstance(w, str) and w.strip())))
        if not custom_words:
            return jsonify({'error': 'Your "Words to Work on" list is empty. Add words to your list first!'}), 400

        if mode == 'random':
            # Totally random letters using standard English tile distribution
            BAG = (
                'E'*12 + 'A'*9 + 'I'*9 + 'O'*8 + 'N'*6 + 'R'*6 + 'T'*6 +
                'L'*4 + 'S'*4 + 'U'*4 + 'D'*4 + 'G'*3 +
                'B'*2 + 'C'*2 + 'M'*2 + 'P'*2 + 'F'*2 + 'H'*2 + 'V'*2 + 'W'*2 + 'Y'*2 +
                'K'*1 + 'J'*1 + 'X'*1 + 'Q'*1 + 'Z'*1
            )
            VOWELS = 'AEIOU'
            min_vowels = max(1, target_len // 4)
            for _ in range(50):
                if must_have:
                    selected = [must_have] + random.choices(BAG, k=max(0, target_len - 1))
                else:
                    selected = random.choices(BAG, k=target_len)
                vowel_count = sum(1 for c in selected if c in VOWELS)
                if vowel_count >= min_vowels and vowel_count < target_len:
                    random.shuffle(selected)
                    shuffled_letters = "".join(selected)
                    break
            else:
                if must_have:
                    selected = [must_have] + random.choices(BAG, k=max(0, target_len - 1))
                    random.shuffle(selected)
                    shuffled_letters = "".join(selected)
                else:
                    shuffled_letters = "".join(random.choices(BAG, k=target_len))
        else:
            # Word of Max Length Guaranteed: Pick a random word of target length from custom_words
            candidates = [w for w in custom_words if len(w) == target_len]
            if must_have:
                candidates = [w for w in candidates if must_have in w]
            if not candidates:
                if must_have:
                    return jsonify({'error': f'No words of length {target_len} containing "{must_have}" found in "Words to Work on".'}), 400
                available_lens = sorted(list(set(len(w) for w in custom_words)))
                if available_lens:
                    return jsonify({'error': f'No words of length {target_len} found in "Words to Work on". Available lengths: {", ".join(str(l) for l in available_lens)}.'}), 400
                else:
                    return jsonify({'error': 'Your "Words to Work on" list is empty. Add words to your list first!'}), 400

            chosen_word = random.choice(candidates)
            letters_list = list(chosen_word)
            random.shuffle(letters_list)
            for _ in range(5):
                if "".join(letters_list) != chosen_word or len(letters_list) <= 3:
                    break
                random.shuffle(letters_list)
            shuffled_letters = "".join(letters_list)

        from collections import Counter, defaultdict
        input_counter = Counter(shuffled_letters)
        input_len = len(shuffled_letters)
        results = []
        for word in custom_words:
            if len(word) < min_len or len(word) > input_len:
                continue
            word_counter = Counter(word)
            if all(input_counter[ch] >= count for ch, count in word_counter.items()):
                results.append(word)

        results.sort(key=lambda x: (-len(x), x))
        has_full_word = any(len(w) == len(shuffled_letters) for w in results)

        return jsonify({
            'letters': shuffled_letters,
            'results': results,
            'count': len(results),
            'mode': mode,
            'has_full_word': has_full_word
        })

    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    word_list = dictionary['words']
    lens = dictionary['lens']
    
    if mode == 'random':
        # Totally random letters using standard English tile distribution
        BAG = (
            'E'*12 + 'A'*9 + 'I'*9 + 'O'*8 + 'N'*6 + 'R'*6 + 'T'*6 +
            'L'*4 + 'S'*4 + 'U'*4 + 'D'*4 + 'G'*3 +
            'B'*2 + 'C'*2 + 'M'*2 + 'P'*2 + 'F'*2 + 'H'*2 + 'V'*2 + 'W'*2 + 'Y'*2 +
            'K'*1 + 'J'*1 + 'X'*1 + 'Q'*1 + 'Z'*1
        )
        VOWELS = 'AEIOU'
        min_vowels = max(1, target_len // 4)
        for _ in range(50):
            if must_have:
                selected = [must_have] + random.choices(BAG, k=max(0, target_len - 1))
            else:
                selected = random.choices(BAG, k=target_len)
            vowel_count = sum(1 for c in selected if c in VOWELS)
            if vowel_count >= min_vowels and vowel_count < target_len:
                random.shuffle(selected)
                shuffled_letters = "".join(selected)
                break
        else:
            if must_have:
                selected = [must_have] + random.choices(BAG, k=max(0, target_len - 1))
                random.shuffle(selected)
                shuffled_letters = "".join(selected)
            else:
                shuffled_letters = "".join(random.choices(BAG, k=target_len))
    else:
        # Full Word Guaranteed: Pick a random dictionary word of target length and shuffle
        candidates = [word_list[i] for i in range(len(word_list)) if lens[i] == target_len]
        if must_have:
            candidates = [w for w in candidates if must_have in w]
        if not candidates and not must_have:
            candidates = [word_list[i] for i in range(len(word_list)) if lens[i] >= 6]
            
        if not candidates:
            if must_have:
                return jsonify({'error': f'No words of length {target_len} containing "{must_have}" found.'}), 404
            return jsonify({'error': 'No words available in dictionary'}), 400
            
        chosen_word = random.choice(candidates)
        letters_list = list(chosen_word)
        random.shuffle(letters_list)
        for _ in range(5):
            if "".join(letters_list) != chosen_word or len(letters_list) <= 3:
                break
            random.shuffle(letters_list)
        shuffled_letters = "".join(letters_list)
    
    from collections import Counter, defaultdict
    input_counter = Counter(shuffled_letters)
    input_len = len(shuffled_letters)
    
    input_mask = 0
    for char in shuffled_letters:
        if 'A' <= char <= 'Z':
            input_mask |= (1 << (ord(char) - ord('A')))
    input_inv_mask = (~input_mask) & 0xFFFFFFFF
    
    masks = dictionary['masks']
    results = []
    for i in range(len(word_list)):
        if lens[i] < min_len or lens[i] > input_len:
            continue
        if (masks[i] & input_inv_mask) != 0:
            continue
            
        word = word_list[i]
        word_counter = Counter(word)
        is_subanagram = True
        for char, count in word_counter.items():
            if input_counter[char] < count:
                is_subanagram = False
                break
        
        if is_subanagram:
            results.append(word)
            
    results.sort(key=lambda x: (-len(x), x))
    has_full_word = any(len(w) == len(shuffled_letters) for w in results)
    
    return jsonify({
        'letters': shuffled_letters,
        'results': results,
        'count': len(results),
        'mode': mode,
        'has_full_word': has_full_word
    })

@app.route('/api/tools/word-membership', methods=['GET'])
def tools_word_membership():
    word = request.args.get('word', '').upper().strip()
    if not word:
        return jsonify({'error': 'No word provided'}), 400

    # Ensure dictionaries are loaded
    word_validator.ensure_csw_loaded()
    
    in_nwl = word in getattr(word_validator, 'nwl_words', set()) or word in getattr(word_validator, 'long_words', set())
    in_csw = word in getattr(word_validator, 'csw_words', set()) or word in getattr(word_validator, 'long_words', set())
    in_aw = word in getattr(word_validator, 'added_words', set())

    # Build list of valid lists
    lists = []
    if in_nwl:
        lists.append('NWL')
    if in_csw:
        lists.append('CSW')
    if in_aw:
        lists.append('AW')
    if in_csw and not in_nwl:
        lists.append('csw_only')

    new_nwl_dict = load_tools_dictionary('new_nwl')
    new_csw_dict = load_tools_dictionary('new_csw')
    new_added_dict = load_tools_dictionary('new_added')
    all_new_dict = load_tools_dictionary('all_new')

    if new_nwl_dict and word in new_nwl_dict.get('set', set()):
        lists.append('new_nwl')
    if new_csw_dict and word in new_csw_dict.get('set', set()):
        lists.append('new_csw')
    if new_added_dict and word in new_added_dict.get('set', set()):
        lists.append('new_added')
    if all_new_dict and word in all_new_dict.get('set', set()):
        lists.append('all_new')

    is_valid = bool(in_nwl or in_csw or in_aw)
    return jsonify({
        'word': word,
        'valid': is_valid,
        'nwl': in_nwl,
        'csw': in_csw,
        'aw': in_aw,
        'csw_only': in_csw and not in_nwl,
        'new_nwl': bool(new_nwl_dict and word in new_nwl_dict.get('set', set())),
        'new_csw': bool(new_csw_dict and word in new_csw_dict.get('set', set())),
        'new_added': bool(new_added_dict and word in new_added_dict.get('set', set())),
        'all_new': bool(all_new_dict and word in all_new_dict.get('set', set())),
        'lists': lists
    })

@app.route('/api/tools/validate', methods=['POST'])
def tools_validate_word():
    data = request.json
    word = data.get('word', '').upper().strip()
    dict_name = data.get('dictionary', 'NWL')
    
    if not word:
        return jsonify({'error': 'No word provided'}), 400
        
    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    is_valid = word in dictionary['set']
    
    # Try to get definition and pronunciation if valid
    definition = None
    pronunciation = None
    image_url = None
    if is_valid:
        definition, pronunciation = lookup_word_definition_and_pronunciation(word)
        if not definition:
            definition = "No definition available for this word."
        image_url = lookup_definition_image(word)
        
    # Check dictionary membership across NWL, CSW, and Added Words
    word_validator.ensure_csw_loaded()
    nwl_dict = load_tools_dictionary('NWL')
    csw_dict = load_tools_dictionary('CSW')
    in_nwl = word in getattr(word_validator, 'nwl_words', set()) or word in getattr(word_validator, 'long_words', set()) or (nwl_dict and word in nwl_dict.get('set', set()))
    in_csw = word in getattr(word_validator, 'csw_words', set()) or word in getattr(word_validator, 'long_words', set()) or (csw_dict and word in csw_dict.get('set', set()))
    in_aw = word in getattr(word_validator, 'added_words', set())
    lists = []
    if in_nwl:
        lists.append('NWL')
    if in_csw:
        lists.append('CSW')
    if in_aw:
        lists.append('AW')
    if in_csw and not in_nwl:
        lists.append('csw_only')

    new_nwl_dict = load_tools_dictionary('new_nwl')
    new_csw_dict = load_tools_dictionary('new_csw')
    new_added_dict = load_tools_dictionary('new_added')
    all_new_dict = load_tools_dictionary('all_new')

    if new_nwl_dict and word in new_nwl_dict.get('set', set()):
        lists.append('new_nwl')
    if new_csw_dict and word in new_csw_dict.get('set', set()):
        lists.append('new_csw')
    if new_added_dict and word in new_added_dict.get('set', set()):
        lists.append('new_added')
    if all_new_dict and word in all_new_dict.get('set', set()):
        lists.append('all_new')

    import tally_divisions as td
    div_info = td.get_word_division_info(word)
    is_noun, wiki_url, wiki_title = check_is_noun_and_get_wiki(word, definition) if is_valid else (False, None, None)

    resp = jsonify({
        'word': word,
        'is_valid': is_valid,
        'definition': definition,
        'pronunciation': pronunciation,
        'image_url': image_url,
        'lists': lists,
        'is_new': bool(all_new_dict and word in all_new_dict.get('set', set())),
        'division_info': div_info,
        'is_noun': is_noun,
        'wiki_url': wiki_url,
        'wiki_title': wiki_title
    })
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return resp

@app.route('/api/resolve_either_or', methods=['POST'])
def api_resolve_either_or():
    data = request.json or {}
    candidates = data.get('candidates', [])
    dict_name = data.get('dictionary', 'NWL')
    use_aw = data.get('use_added_words', True)

    word_validator.ensure_csw_loaded()
    valid_words = []

    for c in candidates:
        if not c:
            continue
        c_clean = str(c).replace('[', '').replace(']', '').replace('/', '').strip().upper()
        if not c_clean:
            continue
        if word_validator.is_valid_word(c_clean, dict_name, use_added_words=use_aw):
            valid_words.append(c_clean)
        elif word_validator.is_valid_word_authoritative(c_clean) or word_validator.is_added_word(c_clean):
            valid_words.append(c_clean)

    return jsonify({
        'valid_words': valid_words,
        'valid_word': valid_words[0] if valid_words else (candidates[0] if candidates else None)
    })

@app.route('/api/tools/unscramble/random', methods=['GET'])
def tools_unscramble_random():
    import random
    length = request.args.get('length', type=int)
    dict_name = request.args.get('dictionary', 'NWL')
    must_have = request.args.get('must_have', '').upper().strip()
    print(f"[Unscramble-API-Debug] Length: {length}, MustHave: '{must_have}'")
    
    if not length:
        return jsonify({'error': 'Length required'}), 400

    if dict_name == 'words_to_work_on':
        dict_name = 'ALL'

    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    # Filter dictionary for words of exactly this length and containing must_have
    eligible_words = [w for w in dictionary['words'] if len(w) == length]
    if must_have:
        eligible_words = [w for w in eligible_words if must_have in w]
    
    if not eligible_words:
        return jsonify({'error': 'No words found for this length'}), 404
        
    # Pick a random word
    target_word = random.choice(eligible_words)
    
    # Scramble it
    letters = list(target_word)
    random.shuffle(letters)
    jumbled = "".join(letters)
    
    # Find all anagrams
    target_counter = Counter(target_word)
    anagrams = [w for w in eligible_words if Counter(w) == target_counter]
    
    return jsonify({
        'jumbled': jumbled,
        'words': anagrams,
        'count': len(anagrams)
    })

# ==========================================
# REVERSE DICTIONARY (KEY WORD IN DEFINITION)
# ==========================================

_REVERSE_DICT_SEARCH_LIST = None
_REVERSE_DICT_INDEX = None
_REVERSE_DICT_LOCK = threading.Lock()

COMPOSITE_CONCEPTS = {
    # (mean, woman) / ill-tempered, domineering woman
    'virago': {'mean', 'woman'},
    'viragos': {'mean', 'woman'},
    'viragoes': {'mean', 'woman'},
    'shrew': {'mean', 'woman'},
    'shrews': {'mean', 'woman'},
    'termagant': {'mean', 'woman'},
    'termagants': {'mean', 'woman'},
    'vixen': {'mean', 'woman'},
    'vixens': {'mean', 'woman'},
    # (old, woman)
    'crone': {'old', 'woman'},
    'crones': {'old', 'woman'},
    'hag': {'old', 'woman'},
    'hags': {'old', 'woman'},
    'beldam': {'old', 'woman'},
    'beldame': {'old', 'woman'},
    'beldams': {'old', 'woman'},
    # (old, man)
    'geezer': {'old', 'man'},
    'codger': {'old', 'man'},
    # (young, dog)
    'puppy': {'young', 'dog'},
    'pup': {'young', 'dog'},
    # (young, cat)
    'kitten': {'young', 'cat'},
}

def get_reverse_dict_data():
    global _REVERSE_DICT_SEARCH_LIST, _REVERSE_DICT_INDEX, DEFINITIONS_CACHE
    if _REVERSE_DICT_SEARCH_LIST is not None and _REVERSE_DICT_INDEX is not None:
        return _REVERSE_DICT_SEARCH_LIST, _REVERSE_DICT_INDEX
    with _REVERSE_DICT_LOCK:
        if _REVERSE_DICT_SEARCH_LIST is not None and _REVERSE_DICT_INDEX is not None:
            return _REVERSE_DICT_SEARCH_LIST, _REVERSE_DICT_INDEX
        if not DEFINITIONS_CACHE:
            load_definitions()
        search_list = []
        import collections
        index = collections.defaultdict(list)
        idx = 0
        token_pat = re.compile(r'[a-z0-9]+')
        for w, d in (DEFINITIONS_CACHE or {}).items():
            d_low = d.lower()
            search_list.append((w, d, d_low))
            toks = set(token_pat.findall(d_low))
            for tok in toks:
                index[tok].append(idx)
            idx += 1
        _REVERSE_DICT_SEARCH_LIST = search_list
        _REVERSE_DICT_INDEX = index
        return _REVERSE_DICT_SEARCH_LIST, _REVERSE_DICT_INDEX

def get_reverse_dict_search_list():
    s_list, _ = get_reverse_dict_data()
    return s_list

_REVERSE_DICT_VARIANTS_CACHE = {}
_REVERSE_DICT_SYNS_CACHE = {}

def expand_morphological_variants(word):
    """Generate canonical base stems, uninflected forms, and regular inflections for a word."""
    w = word.lower().strip()
    if not w:
        return set()
    if w in _REVERSE_DICT_VARIANTS_CACHE:
        return _REVERSE_DICT_VARIANTS_CACHE[w]

    forms = {w}
    try:
        from nltk.corpus import wordnet as wn
        for pos in (wn.NOUN, wn.VERB, wn.ADJ, wn.ADV):
            m = wn.morphy(w, pos)
            if m:
                forms.add(m.lower())
    except Exception:
        pass

    if w.endswith('ies') and len(w) > 4:
        forms.add(w[:-3] + 'y')
    elif w.endswith('es') and len(w) > 3:
        forms.add(w[:-2])
        forms.add(w[:-1])
    elif w.endswith('s') and not w.endswith('ss') and len(w) > 2:
        forms.add(w[:-1])
    if w.endswith('ing') and len(w) > 4:
        forms.add(w[:-3])
        forms.add(w[:-3] + 'e')
    if w.endswith('ed') and len(w) > 3:
        forms.add(w[:-2])
        forms.add(w[:-1])

    bases = set(forms)
    for b in bases:
        if b.endswith(('s', 'x', 'z', 'ch', 'sh')):
            forms.add(b + 'es')
        elif b.endswith('y') and len(b) > 1 and b[-2] not in 'aeiou':
            forms.add(b[:-1] + 'ies')
        else:
            forms.add(b + 's')

    res = {f for f in forms if len(f) >= 2}
    _REVERSE_DICT_VARIANTS_CACHE[w] = res
    return res

def get_concept_synonyms(word):
    """Extract direct synonyms, hypernyms, and immediate high-affinity concept terms using WordNet."""
    w = word.lower().strip()
    if not w:
        return set()
    if w in _REVERSE_DICT_SYNS_CACHE:
        return _REVERSE_DICT_SYNS_CACHE[w]

    base_variants = expand_morphological_variants(w)
    syns = set(base_variants)
    try:
        from nltk.corpus import wordnet as wn
        target_synsets = wn.synsets(w)
        if not target_synsets:
            for v in base_variants:
                target_synsets = wn.synsets(v)
                if target_synsets:
                    break

        noise_words = {
            'set', 'actor', 'being', 'complex', 'state', 'unit', 'make', 'part', 'thing', 
            'one', 'take', 'put', 'found', 'works', 'still', 'mint', 'mill', 'crop', 
            'form', 'kind', 'type', 'group', 'member', 'point', 'hand', 'place', 'line',
            'action', 'process', 'person', 'entity', 'artifact', 'object', 'matter', 'substance'
        }

        # 1. Direct lemmas of the target word's synsets
        for s in target_synsets:
            for l in s.lemmas():
                name = l.name().replace('_', ' ').lower()
                if ' ' not in name and len(name) >= 3 and name not in noise_words:
                    syns.add(name)

            if s.pos() in ('a', 's'):
                for sim in s.similar_tos():
                    for sl in sim.lemmas():
                        sname = sl.name().replace('_', ' ').lower()
                        if ' ' not in sname and len(sname) >= 3 and sname not in noise_words:
                            syns.add(sname)

            # 2. For noun concepts, expand immediate direct hyponyms only (depth 1)
            elif s.pos() == 'n':
                for hyp in s.hyponyms():
                    for hl in hyp.lemmas():
                        hname = hl.name().replace('_', ' ').lower()
                        if ' ' not in hname and len(hname) >= 3 and hname not in noise_words:
                            syns.add(hname)
    except Exception:
        pass

    # Morphological inflections of the top concept terms (up to 40 primary terms to prevent explosion)
    res = set()
    for t in sorted(syns, key=lambda x: (x != w, len(x)))[:40]:
        res.update(expand_morphological_variants(t))

    _REVERSE_DICT_SYNS_CACHE[w] = res
    return res

@app.route('/api/tools/reverse-dictionary', methods=['GET', 'POST'])
def tools_reverse_dictionary():
    if request.method == 'POST':
        data = request.json or {}
        query = data.get('query', '')
        mode = data.get('mode', 'similar')
        dict_name = data.get('dictionary', 'all')
        length_filter = data.get('length') or data.get('len')
    else:
        query = request.args.get('query', '') or request.args.get('q', '')
        mode = request.args.get('mode') or 'similar'
        dict_name = request.args.get('dictionary') or request.args.get('dict') or 'all'
        length_filter = request.args.get('length') or request.args.get('len')

    query = (query or '').strip()
    if not query:
        return jsonify({'error': 'No query provided', 'results': [], 'count': 0, 'length_counts': {}}), 400

    dict_filter = (dict_name or 'all').upper().strip()

    target_length = None
    if length_filter and str(length_filter).strip().lower() != 'all':
        try:
            target_length = int(length_filter)
        except (ValueError, TypeError):
            pass

    search_list, index = get_reverse_dict_data()
    words = re.findall(r'[a-zA-Z0-9]+', query.lower())
    if not words:
        return jsonify({'query': query, 'mode': mode, 'dictionary': dict_name, 'results': [], 'count': 0, 'length_counts': {}})

    # Token variant groups
    token_variants = []
    token_stem_sets = []
    for w in words:
        if mode == 'exact':
            v_set = expand_morphological_variants(w)
        else:
            v_set = get_concept_synonyms(w)
        if not v_set:
            v_set = {w}
        token_variants.append(v_set)
        token_stem_sets.append(v_set)

    # Multi-word composite concepts handling (e.g. 'mean old woman')
    is_multi_word = len(words) > 1
    req_concepts = set(words)
    relevant_comp_patterns = []
    if is_multi_word and mode == 'similar':
        for comp_term, covered in COMPOSITE_CONCEPTS.items():
            inter = covered.intersection(req_concepts)
            if inter:
                relevant_comp_patterns.append((comp_term, inter))

    # Fast inverted index candidate lookup (super-fast set union / intersection)
    token_candidate_sets = []
    for v_set in token_stem_sets:
        cands = set()
        for term in v_set:
            cands.update(index.get(term, []))
        token_candidate_sets.append(cands)

    if token_candidate_sets:
        matched_indices = set.intersection(*token_candidate_sets)
    else:
        matched_indices = set()

    # Include composite concept matches if applicable
    if relevant_comp_patterns:
        for comp_term, cov in relevant_comp_patterns:
            for idx in index.get(comp_term, []):
                matched_indices.add(idx)

    # Dictionary validator caches
    word_validator.ensure_csw_loaded()
    nwl_dict = load_tools_dictionary('NWL')
    csw_dict = load_tools_dictionary('CSW')
    nwl_set = getattr(word_validator, 'nwl_words', set())
    csw_set = getattr(word_validator, 'csw_words', set())
    aw_set = getattr(word_validator, 'added_words', set())
    long_set = getattr(word_validator, 'long_words', set())
    nwl_dict_set = nwl_dict.get('set', set()) if nwl_dict else set()
    csw_dict_set = csw_dict.get('set', set()) if csw_dict else set()

    exact_phrase = query.lower()

    used_highlight_terms = set(words)
    for w in words:
        used_highlight_terms.update(expand_morphological_variants(w))

    matches = []
    length_counts = {}

    for idx in matched_indices:
        word, defn, d_low = search_list[idx]
        w_len = len(word)

        # Check dictionary membership
        in_nwl = word in nwl_set or word in long_set or word in nwl_dict_set
        in_csw = word in csw_set or word in long_set or word in csw_dict_set
        in_aw = word in aw_set

        if not (in_nwl or in_csw or in_aw):
            continue
        if dict_filter == 'NWL' and not in_nwl:
            continue
        if dict_filter == 'CSW' and not in_csw:
            continue
        if dict_filter in ('AW', 'ADDED_WORDS') and not in_aw:
            continue

        # Tally total length counts across all valid matches
        length_counts[w_len] = length_counts.get(w_len, 0) + 1

        if target_length and w_len != target_length:
            continue

        lists = []
        if in_nwl: lists.append('NWL')
        if in_csw: lists.append('CSW')
        if in_aw: lists.append('AW')

        # Score calculation for ranking:
        # 4 = exact multi-word phrase in definition
        # 3 = all query words directly present in definition
        # 2 = any query word directly present in definition
        # 1 = related concept / synonym match
        score = 1
        if is_multi_word and exact_phrase in d_low:
            score = 4
        elif all(w in d_low for w in words):
            score = 3
        elif any(w in d_low for w in words):
            score = 2

        matched_terms_in_d = {t for t in used_highlight_terms if t in d_low}
        if matched_terms_in_d:
            used_highlight_terms.update(matched_terms_in_d)

        matches.append({
            'word': word,
            'len': w_len,
            'definition': defn,
            'lists': lists,
            'score': score
        })

    # Sort matches:
    # If a specific length is requested: sort by score desc, then word asc
    # If all lengths: sort by length asc, then score desc, then word asc
    if target_length:
        matches.sort(key=lambda x: (-x['score'], x['word']))
    else:
        matches.sort(key=lambda x: (x['len'], -x['score'], x['word']))

    terms_set = set(words)
    for s in token_variants:
        terms_set.update(s)
    if is_multi_word and mode == 'similar':
        terms_set.update(COMPOSITE_CONCEPTS.keys())

    final_highlight_terms = set(used_highlight_terms)
    final_highlight_terms.update(terms_set)
    matched_terms = [t for t in sorted(final_highlight_terms, key=lambda x: -len(x)) if len(t) >= 2]

    return jsonify({
        'query': query,
        'mode': mode,
        'dictionary': dict_name,
        'length': length_filter or 'all',
        'count': len(matches),
        'length_counts': length_counts,
        'results': matches,
        'matched_terms': matched_terms
    })

# --- Private Messaging Routes ---

@app.route('/api/pm/send', methods=['POST'])
def send_private_message():
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401

    # Block timed out users from sending private messages
    user_id = session.get('user_id') or session.get('username')
    is_to, diff_sec, rem_str, to_until, count, reason_val = check_user_timeout(user_id)
    if is_to:
        r_msg = f" Reason: {reason_val}" if reason_val else ""
        return jsonify({'error': f"Your account is currently timed out ({rem_str} remaining).{r_msg} Private messaging is temporarily restricted."}), 403
    
    data = request.json
    target_username = data.get('recipient')
    message_text = data.get('message', '').strip()
    
    if not target_username or not message_text:
        return jsonify({'error': 'Recipient and message required'}), 400
    if len(message_text) > 500:
        message_text = message_text[:500]
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        # Get IDs (Case-insensitive)
        sender = conn.execute('SELECT id, username FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        
        # If sender is a guest and not in DB, auto-create (Legacy session support)
        if not sender and session['username'].startswith('Guest_'):
            import random, string
            dummy_password = ''.join(random.choices(string.ascii_letters + string.digits, k=16))
            password_hash = generate_password_hash(dummy_password, method='pbkdf2:sha256')
            cursor = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (session['username'], password_hash))
            sender = (cursor.lastrowid, session['username'])
            conn.commit()

        receiver = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (target_username,)).fetchone()
        
        # If receiver is a guest and not in DB, we can't easily auto-create without more info,
        # but usually guests who receive PMs have already logged in and should have been created.
        # Fallback: if receiver is Guest_ and not found, they likely aren't online/existent anymore.
        
        if not sender or not receiver:
            return jsonify({'error': 'User not found'}), 404
            
        # Check if receiver has disabled private messages
        pm_setting = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'allow_pm'", (receiver[0],)).fetchone()
        if pm_setting:
            val = str(pm_setting[0]).lower()
            if val in ('false', '0', 'off'):
                return jsonify({'error': 'This user is not accepting private messages'}), 403

        conn.execute('''
            INSERT INTO private_messages (sender_id, receiver_id, sender_username, message)
            VALUES (?, ?, ?, ?)
        ''', (sender[0], receiver[0], sender[1], message_text))
        conn.execute('''
            DELETE FROM private_messages
            WHERE ((sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?))
              AND id NOT IN (
                  SELECT id FROM private_messages
                  WHERE (sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?)
                  ORDER BY timestamp DESC, id DESC
                  LIMIT 50
              )
        ''', (sender[0], receiver[0], receiver[0], sender[0], sender[0], receiver[0], receiver[0], sender[0]))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/pm/conversation/<target_username>', methods=['GET'])
def get_conversation(target_username):
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        # Get IDs (Case-insensitive)
        me = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        if not me and session['username'].startswith('Guest_'):
            import random, string
            dummy_password = ''.join(random.choices(string.ascii_letters + string.digits, k=16))
            password_hash = generate_password_hash(dummy_password, method='pbkdf2:sha256')
            cursor = conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (session['username'], password_hash))
            me = (cursor.lastrowid,)
            conn.commit()

        them = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (target_username,)).fetchone()
        
        if not me or not them:
            return jsonify({'error': 'User not found'}), 404
            
        # Get 50 most recent messages in both directions, returned chronologically
        messages = conn.execute('''
            SELECT sender_username, message, timestamp, is_read, sender_id
            FROM private_messages
            WHERE (sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?)
            ORDER BY timestamp DESC, id DESC
            LIMIT 50
        ''', (me[0], them[0], them[0], me[0])).fetchall()
        messages.reverse()
        
        # Mark as read
        conn.execute('''
            UPDATE private_messages SET is_read = 1
            WHERE sender_id = ? AND receiver_id = ? AND is_read = 0
        ''', (them[0], me[0]))
        conn.commit()
        
        result = []
        for msg in messages:
            result.append({
                'sender': msg[0],
                'message': msg[1],
                'timestamp': msg[2],
                'is_read': msg[3],
                'is_me': msg[4] == me[0]
            })
        return jsonify({'messages': result})
    finally:
        conn.close()

@app.route('/api/pm/clear/<target_username>', methods=['POST'])
def clear_private_messages(target_username):
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        me = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        them = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (target_username,)).fetchone()
        
        if not me or not them:
            return jsonify({'error': 'User not found'}), 404
            
        conn.execute('''
            DELETE FROM private_messages 
            WHERE (sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?)
        ''', (me[0], them[0], them[0], me[0]))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/pm/unread_count', methods=['GET'])
def get_unread_count():
    if 'username' not in session:
        return jsonify({'count': 0})
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        if not user: return jsonify({'count': 0})
        
        count = conn.execute('SELECT COUNT(*) FROM private_messages WHERE receiver_id = ? AND is_read = 0', (user[0],)).fetchone()[0]
        
        # Also return who sent them, ordered by the latest message first
        senders_rows = conn.execute('''
            SELECT sender_username, MAX(timestamp) as latest
            FROM private_messages 
            WHERE receiver_id = ? AND is_read = 0 
            GROUP BY sender_username 
            ORDER BY latest ASC
        ''', (user[0],)).fetchall()
        
        latest_timestamp = conn.execute('SELECT MAX(timestamp) FROM private_messages WHERE receiver_id = ? AND is_read = 0', (user[0],)).fetchone()[0]
        dismissed_row = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'pm_dismissed_ts'", (user[0],)).fetchone()
        dismissed_ts = dismissed_row[0] if dismissed_row else None
        
        return jsonify({
            'count': count, 
            'senders': [s[0] for s in senders_rows],
            'latest_timestamp': latest_timestamp,
            'dismissed_ts': dismissed_ts
        })
    finally:
        conn.close()

@app.route('/api/pm/dismiss', methods=['POST'])
def dismiss_pm_notification():
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
    data = request.json or {}
    ts = data.get('timestamp')
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        if not user:
            return jsonify({'error': 'User not found'}), 404
        if not ts:
            ts = conn.execute('SELECT MAX(timestamp) FROM private_messages WHERE receiver_id = ? AND is_read = 0', (user[0],)).fetchone()[0]
        if ts:
            conn.execute('''
                INSERT INTO user_settings (user_id, setting_key, setting_value)
                VALUES (?, 'pm_dismissed_ts', ?)
                ON CONFLICT(user_id, setting_key) DO UPDATE SET setting_value = excluded.setting_value
            ''', (user[0], str(ts)))
            conn.commit()
        return jsonify({'success': True, 'dismissed_ts': ts})
    finally:
        conn.close()



        










@app.route('/api/tools/random_word', methods=['GET'])
def tools_random_word():
    """Returns a random word based on length and dictionary."""
    dict_name = request.args.get('dictionary', 'NWL')
    length_filter = request.args.get('length', 'all')
    contains_filter = request.args.get('contains', 'all')
    letter_mode = request.args.get('letter_mode', 'contains').strip().lower()
    
    dictionary = load_tools_dictionary(dict_name)
    if not dictionary:
        return jsonify({'error': f'Dictionary {dict_name} not found'}), 404
        
    # Filter by length
    target_len = None
    if length_filter and length_filter.lower() != 'all':
        try:
            target_len = int(length_filter)
        except ValueError:
            pass

    # Filter by required letter
    contains_char = None
    if contains_filter and contains_filter.lower() not in ('all', 'contains', 'contains all', ''):
        c = contains_filter.strip().upper()
        if len(c) == 1 and c.isalpha():
            contains_char = c
            
    load_definitions() # Ensure definitions are loaded to prevent slow API fallbacks
    filtered_words = dictionary['words']
    if target_len:
        filtered_words = [w for w in filtered_words if len(w) == target_len]

    if contains_char:
        if letter_mode == 'starts_with':
            filtered_words = [w for w in filtered_words if w.upper().startswith(contains_char)]
        else:
            filtered_words = [w for w in filtered_words if contains_char in w.upper()]
        
    if not filtered_words:
        msg = 'No words found for the specified criteria'
        if contains_char:
            verb = 'starting with' if letter_mode == 'starts_with' else 'containing'
            msg = f'No words found {verb} "{contains_char}" for the specified criteria'
        return jsonify({'error': msg}), 404
        
    import random
    random_word = None
    # Sample up to 35 random candidates to pick a word with an existing definition
    for _ in range(35):
        cand = random.choice(filtered_words)
        if cand in DEFINITIONS_CACHE:
            random_word = cand
            break
    if not random_word:
        random_word = random.choice(filtered_words)
    
    # Get definition and pronunciation
    definition, pronunciation = lookup_word_definition_and_pronunciation(random_word)
    if not definition:
        definition = "No definition available for this word."
    image_url = lookup_definition_image(random_word)
    is_noun, wiki_url, wiki_title = check_is_noun_and_get_wiki(random_word, definition)
    import tally_divisions as td
    div_info = td.get_word_division_info(random_word)
    lists = get_word_dictionaries(random_word)
    
    resp = jsonify({
        'word': random_word,
        'definition': definition,
        'pronunciation': pronunciation,
        'image_url': image_url,
        'division_info': div_info,
        'is_noun': is_noun,
        'wiki_url': wiki_url,
        'wiki_title': wiki_title,
        'lists': lists,
        'is_new': is_word_in_new_lists(random_word)
    })
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return resp

_WOTD_CACHE = {}

@app.route('/api/tools/wotd', methods=['GET'])
def tools_wotd():
    """Returns a deterministic Word of the Day based on the current date in Chicago timezone."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import hashlib
    
    # Standardize to Chicago timezone matching the rest of the game platform
    chicago_tz = DAILY_TZ
    today_str = datetime.now(chicago_tz).strftime('%Y-%m-%d')
    
    global _WOTD_CACHE
    if _WOTD_CACHE.get('date') == today_str and 'payload' in _WOTD_CACHE:
        response = jsonify(_WOTD_CACHE['payload'])
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return response

    # Load NWL dictionary (default for WOTD)
    dictionary = load_tools_dictionary('NWL')
    if not dictionary:
        return jsonify({'error': 'Dictionary not available'}), 500
        
    # Filter 6-10 letters
    from tally_divisions import is_wotd_eligible
    all_candidates = [w for w in dictionary['words'] if 6 <= len(w) <= 10]
    eligible_words = [w for w in all_candidates if is_wotd_eligible(w)]
    if not eligible_words:
        eligible_words = all_candidates
    eligible_words = sorted(eligible_words)
    
    if not eligible_words:
        return jsonify({'error': 'No eligible words found'}), 500
        
    seed_hash = int(hashlib.md5(today_str.encode()).hexdigest(), 16)
    idx = seed_hash % len(eligible_words)
    wotd = eligible_words[idx]
    
    # Get definition and pronunciation
    definition, pronunciation = lookup_word_definition_and_pronunciation(wotd)
    if not definition:
        definition = "No definition available for this word."
    image_url = lookup_definition_image(wotd)
    is_noun, wiki_url, wiki_title = check_is_noun_and_get_wiki(wotd, definition)
    import tally_divisions as td
    div_info = td.get_word_division_info(wotd)
    lists = get_word_dictionaries(wotd)
    
    payload = {
        'word': wotd,
        'date': today_str,
        'definition': definition,
        'pronunciation': pronunciation,
        'image_url': image_url,
        'division_info': div_info,
        'is_noun': is_noun,
        'wiki_url': wiki_url,
        'wiki_title': wiki_title,
        'lists': lists,
        'is_new': is_word_in_new_lists(wotd)
    }
    _WOTD_CACHE['date'] = today_str
    _WOTD_CACHE['payload'] = payload

    response = jsonify(payload)
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response

@app.route('/api/tools/find-count', methods=['GET'])
def tools_find_count():
    word = request.args.get('word', '').strip().upper()
    if not word:
        return jsonify({'error': 'Word required'}), 400

    try:
        finds = _get_word_finds(word)
        # Newest finder first; only the 10 most recent are shown (oldest bumped out of sight).
        finds = sorted(finds, key=lambda x: str(x.get('timestamp', '')), reverse=True)
        recent_finds = finds[:10]
        
        # Check if the word is valid in dictionaries (NWL, CSW, supplementary 16+, or added words)
        is_valid = word_validator.is_valid_word(word, 'ALL + AW', use_added_words=True)
        
        # Tally division information (used only for the division badge)
        import tally_divisions as td
        div_info = td.get_word_division_info(word)
        tally_count = div_info.get('count', 0)
        
        # Count is ALWAYS the number of recorded finders (registered users, no Guests, no 24h rooms),
        # so the count and the finder list can never disagree.
        total_count = len(finds)
        
        return jsonify({
            'word': word,
            'count': total_count,
            'tally_count': tally_count,
            'registered_count': len(finds),
            'recent': recent_finds,
            'is_valid': is_valid,
            'length': len(word),
            'has_divisions': div_info.get('has_divisions', False),
            'division': div_info.get('division', 1),
            'max_divisions': div_info.get('max_divisions', 1),
            'points': div_info.get('points', 0),
            'max_points': div_info.get('max_points', 0),
            'division_str': div_info.get('division_str', '')
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/tools/words-good-at', methods=['GET'])
def tools_words_good_at():
    try:
        target_username = (request.args.get('username') or '').strip()
        logged_in_user = session.get('username')
        
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        
        # If no username specified, do not default to jeffb or any user; start off empty
        if not target_username:
            conn.close()
            limit = min(200, max(10, int(request.args.get('limit', 100))))
            return jsonify({
                'success': True,
                'username': '',
                'country_flag': '',
                'total_unique_words': 0,
                'total_finds': 0,
                'rarest_division': 1,
                'words': [],
                'total_count': 0,
                'page': 1,
                'limit': limit,
                'total_pages': 0
            })
        
        is_all_players = (target_username.lower() == 'all')
        if is_all_players:
            user_id = None
            canonical_username = 'All'
            country_flag = ''
        else:
            # Look up user in db
            user_row = conn.execute("SELECT id, username, country_flag FROM users WHERE username = ? COLLATE NOCASE", (target_username,)).fetchone()
            if not user_row:
                conn.close()
                return jsonify({
                    'success': False,
                    'error': f"Player '{target_username}' not found or has no recorded games."
                }), 404
                
            user_id = user_row['id']
            canonical_username = user_row['username']
            country_flag = user_row['country_flag'] or ''
        
        # Filters and sorting
        search_filter = (request.args.get('search') or '').strip().upper()
        length_filter = (request.args.get('length') or 'all').strip().lower()
        division_filter = (request.args.get('division') or 'all').strip().lower()
        wordlist_filter = (request.args.get('wordlist') or 'all').strip().upper()
        show_all = str(request.args.get('all', '')).strip().lower() in ('1', 'true', 'yes')
        target_division = None
        if division_filter != 'all':
            try:
                div_val = int(division_filter)
                if 1 <= div_val <= 5:
                    target_division = div_val
            except ValueError:
                pass
        sort_by = (request.args.get('sort') or 'count').strip().lower()
        page = max(1, int(request.args.get('page', 1)))
        limit = min(200, max(10, int(request.args.get('limit', 100))))
        
        if is_all_players:
            query_parts = [
                "SELECT uwt.word, SUM(uwt.find_count) AS find_count, MAX(uwt.last_found_at) AS last_found_at "
                "FROM user_word_tallies uwt JOIN users u ON uwt.user_id = u.id "
                "WHERE u.username NOT LIKE 'Guest_%'"
            ]
            params = []
        else:
            query_parts = ["SELECT uwt.word, uwt.find_count, uwt.last_found_at FROM user_word_tallies uwt WHERE uwt.user_id = ?"]
            params = [user_id]
        
        if search_filter:
            query_parts.append("AND uwt.word LIKE ?")
            params.append(f"%{search_filter}%")
            
        if length_filter != 'all':
            if length_filter in ('16+', '16_plus'):
                query_parts.append("AND LENGTH(uwt.word) >= 16")
            elif length_filter.endswith('+'):
                try:
                    len_val = int(length_filter[:-1])
                    query_parts.append("AND LENGTH(uwt.word) >= ?")
                    params.append(len_val)
                except ValueError:
                    pass
            else:
                try:
                    len_val = int(length_filter)
                    query_parts.append("AND LENGTH(uwt.word) = ?")
                    params.append(len_val)
                except ValueError:
                    pass
        
        # Get overall totals for user (or all players)
        if is_all_players:
            total_unique_row = conn.execute(
                "SELECT COUNT(DISTINCT uwt.word), COALESCE(SUM(uwt.find_count), 0) "
                "FROM user_word_tallies uwt JOIN users u ON uwt.user_id = u.id "
                "WHERE u.username NOT LIKE 'Guest_%'"
            ).fetchone()
        else:
            total_unique_row = conn.execute("SELECT COUNT(*), SUM(find_count) FROM user_word_tallies WHERE user_id = ?", (user_id,)).fetchone()
        total_unique = (total_unique_row[0] or 0) if total_unique_row else 0
        total_finds = (total_unique_row[1] or 0) if total_unique_row else 0

        if sort_by == 'never_found':
            if is_all_players:
                found_rows = conn.execute(
                    "SELECT DISTINCT uwt.word FROM user_word_tallies uwt JOIN users u ON uwt.user_id = u.id "
                    "WHERE u.username NOT LIKE 'Guest_%'"
                ).fetchall()
            else:
                found_rows = conn.execute("SELECT word FROM user_word_tallies WHERE user_id = ?", (user_id,)).fetchall()
            found_set = {str(r['word']).strip().upper() for r in found_rows if r['word']}
            top_players_rows = conn.execute("""
                SELECT u.username, u.country_flag, COUNT(uwt.id) as word_count, SUM(uwt.find_count) as total_finds
                FROM user_word_tallies uwt
                JOIN users u ON uwt.user_id = u.id
                WHERE u.username NOT LIKE 'Guest_%'
                GROUP BY u.id
                ORDER BY word_count DESC, total_finds DESC
                LIMIT 10
            """).fetchall()
            top_players = [{
                'username': r['username'],
                'country_flag': r['country_flag'] or '',
                'word_count': r['word_count'],
                'total_finds': r['total_finds']
            } for r in top_players_rows]
            conn.close()

            if wordlist_filter == 'NWL':
                vocab = word_validator.load_dictionary('NWL', use_added_words=False)
            elif wordlist_filter == 'CSW':
                vocab = word_validator.load_dictionary('CSW', use_added_words=False)
            elif wordlist_filter in ('CSW_ONLY', 'CSW ONLY'):
                vocab = word_validator.load_dictionary('CSW', use_added_words=False) - word_validator.load_dictionary('NWL', use_added_words=False)
            elif wordlist_filter == 'AW':
                vocab = word_validator.load_dictionary('AW', use_added_words=True)
            else:
                vocab = word_validator.load_dictionary('NWL', use_added_words=False) | word_validator.load_dictionary('CSW', use_added_words=False)

            len_exact = None
            len_min = None
            if length_filter != 'all':
                if length_filter in ('16+', '16_plus'):
                    len_min = 16
                elif length_filter.endswith('+'):
                    try:
                        len_min = int(length_filter[:-1])
                    except ValueError:
                        pass
                else:
                    try:
                        len_exact = int(length_filter)
                    except ValueError:
                        pass

            candidates = []
            for w in vocab:
                if w in found_set:
                    continue
                if search_filter and search_filter not in w:
                    continue
                wl = len(w)
                if len_exact is not None and wl != len_exact:
                    continue
                if len_min is not None and wl < len_min:
                    continue
                candidates.append(w)

            candidates.sort(key=lambda x: (len(x), x))
            import tally_divisions as td
            words_data = []
            max_div_found = 1
            total_matching = 0
            cap = 1000
            for w in candidates:
                div_info = td.get_word_division_info(w)
                d_val = div_info.get('division', 1)
                if target_division is not None and d_val != target_division:
                    continue
                total_matching += 1
                if d_val > max_div_found:
                    max_div_found = d_val
                if len(words_data) < cap:
                    words_data.append({
                        'word': w,
                        'length': len(w),
                        'find_count': 0,
                        'last_found_at': None,
                        'division': d_val,
                        'max_divisions': div_info.get('max_divisions', 1),
                        'points': div_info.get('points', 0),
                        'max_points': div_info.get('max_points', 0),
                        'division_str': div_info.get('division_str', ''),
                        'is_hard': td.is_word_hard_by_tally(w)
                    })

            return jsonify({
                'success': True,
                'username': canonical_username,
                'country_flag': country_flag,
                'total_unique_words': total_unique,
                'total_finds': total_finds,
                'filtered_count': total_matching,
                'page': 1,
                'limit': cap,
                'total_pages': 1,
                'rarest_division': max_div_found,
                'words': words_data,
                'top_players': top_players
            })
        
        if is_all_players:
            query_parts.append("GROUP BY uwt.word")

        # Sorting
        if sort_by == 'recent':
            query_parts.append("ORDER BY last_found_at DESC" if is_all_players else "ORDER BY uwt.last_found_at DESC")
        else: # 'count' (Most Found)
            query_parts.append("ORDER BY find_count DESC, LENGTH(uwt.word) DESC" if is_all_players else "ORDER BY uwt.find_count DESC, LENGTH(uwt.word) DESC")
            
        offset = (page - 1) * limit
        need_python_filter = (target_division is not None) or (wordlist_filter in ('NWL', 'CSW', 'CSW_ONLY', 'CSW ONLY', 'AW'))
        if show_all or need_python_filter:
            rows = conn.execute(" ".join(query_parts), params).fetchall()
            filtered_count = len(rows)
        else:
            count_sql = "SELECT COUNT(*) FROM (" + " ".join(query_parts) + ")"
            filtered_count = conn.execute(count_sql, params).fetchone()[0]
            query_parts.append(f"LIMIT {limit} OFFSET {offset}")
            rows = conn.execute(" ".join(query_parts), params).fetchall()
        
        # Top 10 featured players who have recorded word tallies
        top_players_rows = conn.execute("""
            SELECT u.username, u.country_flag, COUNT(uwt.id) as word_count, SUM(uwt.find_count) as total_finds
            FROM user_word_tallies uwt
            JOIN users u ON uwt.user_id = u.id
            WHERE u.username NOT LIKE 'Guest_%'
            GROUP BY u.id
            ORDER BY word_count DESC, total_finds DESC
            LIMIT 10
        """).fetchall()
        
        top_players = [{
            'username': r['username'],
            'country_flag': r['country_flag'] or '',
            'word_count': r['word_count'],
            'total_finds': r['total_finds']
        } for r in top_players_rows]
        
        conn.close()
        
        import tally_divisions as td
        words_data = []
        max_div_found = 1
        
        if not need_python_filter:
            for r in rows:
                w = r['word']
                c = r['find_count']
                div_info = td.get_word_division_info(w)
                is_hard = td.is_word_hard_by_tally(w)
                d_val = div_info.get('division', 1)
                if d_val > max_div_found:
                    max_div_found = d_val
                words_data.append({
                    'word': w,
                    'length': len(w),
                    'find_count': c,
                    'last_found_at': r['last_found_at'],
                    'division': d_val,
                    'max_divisions': div_info.get('max_divisions', 1),
                    'points': div_info.get('points', 0),
                    'max_points': div_info.get('max_points', 0),
                    'division_str': div_info.get('division_str', ''),
                    'is_hard': is_hard
                })
        else:
            matching_entries = []
            for r in rows:
                w = r['word']
                if wordlist_filter in ('NWL', 'CSW', 'AW'):
                    if wordlist_filter not in get_word_dictionaries(w):
                        continue
                elif wordlist_filter in ('CSW_ONLY', 'CSW ONLY'):
                    dicts = get_word_dictionaries(w)
                    if not ('CSW' in dicts and 'NWL' not in dicts):
                        continue
                div_info = td.get_word_division_info(w)
                d_val = div_info.get('division', 1)
                if target_division is not None and d_val != target_division:
                    continue
                if d_val > max_div_found:
                    max_div_found = d_val
                matching_entries.append((r, div_info))
            filtered_count = len(matching_entries)
            slice_entries = matching_entries if show_all else matching_entries[offset:offset + limit]
            for r, div_info in slice_entries:
                w = r['word']
                c = r['find_count']
                words_data.append({
                    'word': w,
                    'length': len(w),
                    'find_count': c,
                    'last_found_at': r['last_found_at'],
                    'division': div_info.get('division', 1),
                    'max_divisions': div_info.get('max_divisions', 1),
                    'points': div_info.get('points', 0),
                    'max_points': div_info.get('max_points', 0),
                    'division_str': div_info.get('division_str', ''),
                    'is_hard': td.is_word_hard_by_tally(w)
                })
            
        return jsonify({
            'success': True,
            'username': canonical_username,
            'country_flag': country_flag,
            'total_unique_words': total_unique,
            'total_finds': total_finds,
            'filtered_count': filtered_count,
            'page': page,
            'limit': limit,
            'total_pages': max(1, (filtered_count + limit - 1) // limit),
            'rarest_division': max_div_found,
            'words': words_data,
            'top_players': top_players
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/round-replay', methods=['GET'])
def get_round_replay():
    game_id = request.args.get('game_id')
    room_id = request.args.get('room_id')
    round_number = request.args.get('round_number')
    username = request.args.get('username')
    timestamp = request.args.get('timestamp')
    word = request.args.get('word')

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        row = None
        if game_id and str(game_id).isdigit():
            cur.execute("SELECT * FROM round_history WHERE id = ?", (int(game_id),))
            row = cur.fetchone()
            if row and word and word.strip().upper() not in (row['words_json'] or '').upper():
                row = None

        if not row and word:
            clean_word = word.strip().upper()
            w_pattern = f'%"{clean_word}"%'
            if username and room_id and round_number:
                cur.execute("""
                    SELECT rh.* 
                    FROM round_history rh
                    JOIN users u ON rh.user_id = u.id
                    WHERE rh.words_json LIKE ? AND rh.room_id = ? AND rh.round_number = ? AND u.username = ? COLLATE NOCASE
                    ORDER BY rh.id DESC LIMIT 1
                """, (w_pattern, room_id, int(round_number), username))
                row = cur.fetchone()
            if not row and username and room_id:
                cur.execute("""
                    SELECT rh.* 
                    FROM round_history rh
                    JOIN users u ON rh.user_id = u.id
                    WHERE rh.words_json LIKE ? AND rh.room_id = ? AND u.username = ? COLLATE NOCASE
                    ORDER BY rh.id DESC LIMIT 1
                """, (w_pattern, room_id, username))
                row = cur.fetchone()
            if not row and username:
                cur.execute("""
                    SELECT rh.* 
                    FROM round_history rh
                    JOIN users u ON rh.user_id = u.id
                    WHERE rh.words_json LIKE ? AND u.username = ? COLLATE NOCASE
                    ORDER BY rh.id DESC LIMIT 1
                """, (w_pattern, username))
                row = cur.fetchone()
            if not row and room_id:
                cur.execute("""
                    SELECT * FROM round_history 
                    WHERE words_json LIKE ? AND room_id = ?
                    ORDER BY id DESC LIMIT 1
                """, (w_pattern, room_id))
                row = cur.fetchone()
            if not row:
                cur.execute("""
                    SELECT * FROM round_history 
                    WHERE words_json LIKE ?
                    ORDER BY id DESC LIMIT 1
                """, (w_pattern,))
                row = cur.fetchone()

        if not row and room_id and round_number:
            if username:
                cur.execute("""
                    SELECT rh.* 
                    FROM round_history rh
                    JOIN users u ON rh.user_id = u.id
                    WHERE rh.room_id = ? AND rh.round_number = ? AND u.username = ? COLLATE NOCASE
                    ORDER BY rh.id DESC LIMIT 1
                """, (room_id, int(round_number), username))
                row = cur.fetchone()
            if not row:
                cur.execute("""
                    SELECT * FROM round_history 
                    WHERE room_id = ? AND round_number = ?
                    ORDER BY id DESC LIMIT 1
                """, (room_id, int(round_number)))
                row = cur.fetchone()

        # Check in active rooms memory if still not found
        if not row and room_id:
            from game_room import room_manager
            if room_manager and hasattr(room_manager, 'rooms') and room_id in room_manager.rooms:
                room = room_manager.rooms[room_id]
                if hasattr(room, 'board') and room.board:
                    players = list(room.players.values()) if isinstance(room.players, dict) else room.players
                    target_player = next((p for p in players if getattr(p, 'username', '') == username), None) if username else (players[0] if players else None)
                    p_words = getattr(target_player, 'submitted_words', []) if target_player else []
                    p_score = getattr(target_player, 'score', 0) if target_player else 0
                    all_w = sorted(list(getattr(room, 'all_words', []))) if getattr(room, 'all_words', None) else []
                    if not all_w and room.board:
                        try:
                            from board_generator import solve_board
                            all_w = solve_board(room.board)
                        except Exception:
                            all_w = []
                    return jsonify({
                        'success': True,
                        'round': {
                            'game_id': None,
                            'room_id': room.room_id,
                            'game_type': getattr(room, 'game_type', 'accumulative'),
                            'round_number': getattr(room, 'current_round', 1),
                            'board': room.board,
                            'dimensions': getattr(room, 'board_dimensions', f"{len(room.board)}x{len(room.board[0])}"),
                            'words': p_words,
                            'all_words': all_w,
                            'total_score': p_score,
                            'round_start_time': getattr(room, 'round_start_time', 0),
                            'round_duration': getattr(room, 'time_limit', 60),
                            'timestamp': getattr(room, 'last_round_timestamp', time.time()),
                            'board_format': getattr(room, 'board_format', 'Normal'),
                            'bonus_word': getattr(room, 'bonus_word', None),
                            'bonus_cell': getattr(room, 'bonus_cell', None)
                        }
                    })

        # Check tournament rounds if room_id is tournament_...
        if not row and room_id and str(room_id).startswith('tournament_'):
            import re
            t_match = re.search(r'tournament_(?:hist_)?(\d+)', str(room_id))
            if t_match:
                t_id = int(t_match.group(1))
                r_num = int(round_number) if round_number and str(round_number).isdigit() else 1
                
                # Check active round censoring security
                cur.execute("SELECT status, current_round, parameters FROM tournaments WHERE id = ?", (t_id,))
                t_info = cur.fetchone()
                if t_info and t_info['status'] == 'active' and t_info['current_round'] == r_num:
                    req_user_id = session.get('user_id')
                    user_has_completed = False
                    if req_user_id and not session.get('is_guest'):
                        comp_row = cur.execute(
                            "SELECT 1 FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ? AND submitted_at IS NOT NULL",
                            (t_id, r_num, req_user_id)
                        ).fetchone()
                        if comp_row:
                            user_has_completed = True
                    if not user_has_completed:
                        target_u_row = None
                        if username:
                            cur.execute("SELECT id FROM users WHERE username = ? COLLATE NOCASE", (username,))
                            target_u_row = cur.fetchone()
                        if not target_u_row or target_u_row['id'] != req_user_id:
                            return jsonify({'success': False, 'error': 'Replay not available until you complete your turn.'}), 403

                cur.execute("SELECT * FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?", (t_id, r_num))
                t_round = cur.fetchone()
                if t_round:
                    b_raw = json.loads(t_round['board_data']) if t_round['board_data'] else []
                    t_board = []
                    t_all_words = []
                    t_bonus_word = ''
                    t_bonus_cell = None
                    t_board_format = 'Normal'
                    if isinstance(b_raw, dict):
                        t_board = b_raw.get('board', [])
                        t_all_words = b_raw.get('all_words', [])
                        t_bonus_word = b_raw.get('bonus_word', '')
                        t_bonus_cell = b_raw.get('bonus_cell', None)
                        t_board_format = b_raw.get('board_format', 'Normal')
                    else:
                        t_board = b_raw

                    if not t_all_words and t_board:
                        try:
                            from board_generator import solve_board
                            t_all_words = solve_board(t_board, min_word_length=3)
                        except Exception as e:
                            print("[round-replay] tournament solve_board fallback failed:", e)

                    t_words = []
                    t_score = 0
                    t_start_time = t_round['start_time'] or 0
                    if username:
                        cur.execute("""
                            SELECT ts.* FROM tournament_scores ts
                            JOIN users u ON ts.user_id = u.id
                            WHERE ts.tournament_id = ? AND ts.round_number = ? AND u.username = ? COLLATE NOCASE
                        """, (t_id, r_num, username))
                        s_row = cur.fetchone()
                        if s_row:
                            t_words = json.loads(s_row['submitted_words']) if s_row['submitted_words'] else []
                            t_score = s_row['score'] or 0
                            t_start_time = s_row['round_start_time'] or t_start_time

                    t_params = {}
                    if t_info and t_info['parameters']:
                        try:
                            t_params = json.loads(t_info['parameters'])
                        except:
                            t_params = {}
                    t_duration = t_params.get('time_limit', 60)

                    return jsonify({
                        'success': True,
                        'round': {
                            'game_id': None,
                            'room_id': room_id,
                            'game_type': 'tournament',
                            'round_number': r_num,
                            'board': t_board,
                            'dimensions': f"{len(t_board)}x{len(t_board[0])}" if t_board and isinstance(t_board, list) and isinstance(t_board[0], list) else "4x4",
                            'words': t_words,
                            'all_words': sorted(list(set(t_all_words))),
                            'total_score': t_score,
                            'round_start_time': t_start_time,
                            'round_duration': t_duration,
                            'timestamp': (t_round['end_time'] or time.time()) * 1000,
                            'board_format': t_board_format,
                            'bonus_word': t_bonus_word,
                            'bonus_cell': t_bonus_cell
                        }
                    })

        if not row:
            return jsonify({'success': False, 'error': 'Round replay details not available for this find.'}), 404

        board = json.loads(row['board_json']) if row['board_json'] else []
        words = json.loads(row['words_json']) if row['words_json'] else []
        all_words = []
        if 'all_solutions_json' in row.keys() and row['all_solutions_json']:
            try:
                all_words = json.loads(row['all_solutions_json'])
            except Exception:
                all_words = []
        if not all_words and row['room_id'] and row['round_number']:
            try:
                cur.execute("SELECT all_solutions_json FROM round_history WHERE room_id = ? AND round_number = ? AND all_solutions_json IS NOT NULL AND length(all_solutions_json) > 2 LIMIT 1", (row['room_id'], row['round_number']))
                alt = cur.fetchone()
                if alt and alt['all_solutions_json']:
                    all_words = json.loads(alt['all_solutions_json'])
            except Exception:
                pass

        # Validate that all_words actually matches board letters; if not, re-solve
        board_mismatch = False
        if board and all_words:
            try:
                if isinstance(board[0], list):
                    if isinstance(board[0][0], list):
                        b_letters = set(''.join(cell for face in board for row_c in face for cell in row_c).upper())
                    else:
                        b_letters = set(''.join(cell for row_c in board for cell in row_c).upper())
                else:
                    b_letters = set(''.join(board).upper())
                sample = all_words[:15]
                mismatches = sum(1 for sw in sample if any(ch not in b_letters for ch in sw.upper()))
                if mismatches >= 3:
                    board_mismatch = True
            except Exception:
                pass

        if (not all_words or board_mismatch) and board:
            try:
                from board_generator import solve_board
                all_words = solve_board(board, min_word_length=3)
            except Exception as e:
                print("[round-replay] solve_board fallback failed:", e)

        # Always ensure all valid player submitted words are included in all_words
        all_words_set = set(all_words)
        if words:
            for w in words:
                w_str = (w.get('word') if isinstance(w, dict) else str(w) or '').strip().upper()
                is_pen = isinstance(w, dict) and (w.get('is_penalty') or (w.get('points') is not None and w.get('points') < 0))
                if w_str and not is_pen:
                    all_words_set.add(w_str)
        all_words = sorted(list(all_words_set))
        
        dims = row['board_dimensions']
        if not dims:
            if row['game_type'] == '3d':
                dims = '3x3x3'
            else:
                dims = f"{len(board)}x{len(board[0])}" if board and isinstance(board, list) and isinstance(board[0], list) else "4x4"

        round_data = {
            'game_id': row['id'],
            'room_id': row['room_id'],
            'game_type': row['game_type'] or 'accumulative',
            'round_number': row['round_number'],
            'board': board,
            'dimensions': dims,
            'words': words,
            'all_words': sorted(list(set(all_words))),
            'total_score': row['total_score'],
            'round_start_time': row['round_start_time'],
            'round_duration': row['round_duration'] or 60,
            'timestamp': row['timestamp'],
            'board_format': row['board_format'] or 'Normal',
            'bonus_word': row['bonus_word'],
            'bonus_cell': json.loads(row['bonus_cell']) if row['bonus_cell'] else None
        }
        return jsonify({'success': True, 'round': round_data})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/tools/new-users', methods=['GET'])
@app.route('/api/tools/player-stats', methods=['GET'])
def tools_new_users():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        
        # 1. Total registered users (non-guests)
        cur.execute("SELECT COUNT(*) FROM users WHERE username NOT LIKE 'Guest_%'")
        total_users = cur.fetchone()[0]
        
        # 2. Registrations this week (last 7 days rolling)
        cur.execute("SELECT COUNT(*) FROM users WHERE username NOT LIKE 'Guest_%' AND created_at >= datetime('now', '-7 days')")
        registrations_this_week = cur.fetchone()[0]
        
        # 3. All registered users ordered newest first
        cur.execute("""
            SELECT id, username, country_flag, created_at
            FROM users
            WHERE username NOT LIKE 'Guest_%'
            ORDER BY (created_at IS NULL), created_at DESC, id DESC
        """)
        rows = cur.fetchall()
        users = []
        for r in rows:
            users.append({
                'id': r['id'],
                'username': r['username'],
                'country_flag': r['country_flag'] or '',
                'created_at': r['created_at'] or ''
            })

        online_count = room_manager.get_online_count() if 'room_manager' in globals() else 0
        unique_users_today, unique_guests_today = get_daily_login_counts()

        return jsonify({
            'total_users': total_users,
            'registered_users': total_users,
            'online_count': online_count,
            'unique_users_today': unique_users_today,
            'unique_guests_today': unique_guests_today,
            'registrations_this_week': registrations_this_week,
            'users': users
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


_WORD_CHART_DIST_CACHE = {}

def _compute_word_chart_distributions():
    from word_validator import word_validator
    word_validator.ensure_csw_loaded()

    nwl_set = word_validator.nwl_words
    csw_set = word_validator.csw_words
    aw_set = word_validator.added_words
    long_set = word_validator.long_words
    cache_key = (len(nwl_set), len(csw_set), len(aw_set), len(long_set))
    cached_dist = _WORD_CHART_DIST_CACHE.get(cache_key)
    if cached_dist is not None:
        return cached_dist

    def get_dist(w_set):
        dist = {str(i): 0 for i in range(3, 16)}
        dist["16+"] = 0
        for w in list(w_set):
            l = len(w)
            if l < 3: continue
            elif l >= 16: dist["16+"] += 1
            else: dist[str(l)] += 1
        return dist

    nwl_snap = {w for w in nwl_set if len(w) >= 3}
    csw_snap = {w for w in csw_set if len(w) >= 3}
    aw_snap = {w for w in aw_set if len(w) >= 3}
    long_snap = {w for w in long_set if len(w) >= 3}
    all_unique_set = nwl_snap | csw_snap | aw_snap | long_snap

    dict_totals = {
        'nwl': len(nwl_snap),
        'csw': len(csw_snap),
        'aw': len(aw_snap),
        'long': len(long_snap),
        'all': len(all_unique_set)
    }
    dict_distributions = {
        'nwl': get_dist(nwl_snap),
        'csw': get_dist(csw_snap),
        'aw': get_dist(aw_snap),
        'long': get_dist(long_snap),
        'all': get_dist(all_unique_set)
    }
    _WORD_CHART_DIST_CACHE.clear()
    _WORD_CHART_DIST_CACHE[cache_key] = (dict_totals, dict_distributions)
    return dict_totals, dict_distributions

@app.route('/api/tools/word-chart', methods=['GET'])
def tools_word_chart():
    try:
        import tally_divisions as td
        from word_validator import word_validator
        word_validator.ensure_csw_loaded()

        # 1. Total & length distribution per dictionary (cached by set sizes)
        dict_totals, dict_distributions = _compute_word_chart_distributions()

        # 2. Points & Divisions by letter length (2 to 16+)
        points_and_divisions = []
        td.get_word_stats()

        for length in range(3, 16):
            base_pts = td.get_base_points(length)
            num_divs = td.get_num_divisions(length)
            max_pts = td.get_max_points(length)
            bonus_premium = length
            total_bonus = base_pts + bonus_premium if base_pts > 0 else 0
            max_tally = td.get_max_count_by_length(length)

            if length <= 2:
                div_range_str = "0 pts"
                hard_designation = "Standard (0 pts)"
            elif length <= 4:
                div_range_str = f"{base_pts} pt"
                hard_designation = "Standard"
            else:
                div_range_str = f"{base_pts} – {max_pts} pts"
                thresh = td.get_hard_threshold(length)
                if length >= 10:
                    hard_designation = "All Words (100% Hard)"
                elif thresh == num_divs:
                    hard_designation = f"Division {thresh} (Rarest)"
                else:
                    hard_designation = f"Divisions {thresh} – {num_divs}"

            div_list = []
            if num_divs == 1:
                div_list.append({
                    'division': 1,
                    'points': base_pts,
                    'label': f"Div 1 ({base_pts} pt{'s' if base_pts != 1 else ''})"
                })
            else:
                for d in range(1, num_divs + 1):
                    p = base_pts + (d - 1)
                    div_list.append({
                        'division': d,
                        'points': p,
                        'label': f"Div {d} ({p} pts)"
                    })

            points_and_divisions.append({
                'length': str(length),
                'length_label': f"{length} Letters",
                'base_score': base_pts,
                'bonus_premium': f"+{bonus_premium} pts",
                'total_bonus_score': f"{total_bonus} pts" if base_pts > 0 else "0 pts",
                'total_bonus_val': total_bonus,
                'num_divisions': num_divs,
                'division_points_range': div_range_str,
                'max_points': max_pts,
                'hard_threshold': hard_designation,
                'max_tally_finds': max_tally,
                'divisions': div_list
            })

        points_and_divisions.append({
            'length': '16+',
            'length_label': '16+ Letters',
            'base_score': '37+ (4/L)',
            'bonus_premium': '+Length',
            'total_bonus_score': '37 + (2 × Length)',
            'total_bonus_val': 52,
            'num_divisions': 5,
            'division_points_range': '37 – 41+ pts',
            'max_points': '41+ pts',
            'hard_threshold': 'All Words (100% Hard)',
            'max_tally_finds': td.get_max_count_by_length(16),
            'divisions': [
                {'division': d, 'points': 37 + (d - 1), 'label': f"Div {d} ({37 + (d - 1)}+ pts)"}
                for d in range(1, 6)
            ]
        })

        # 3. Dynamic Word Lookup if requested
        word_query = (request.args.get('word') or '').strip().upper()
        lookup_result = None
        if word_query:
            if not getattr(word_validator, 'use_offensive_words', False) and word_query in getattr(word_validator, 'offensive_words', set()):
                lookup_result = None
            else:
                div_info = td.get_word_division_info(word_query)
                is_hard = td.is_word_hard_by_tally(word_query)
                definition, pronunciation = lookup_word_definition_and_pronunciation(word_query)
                dict_lists = get_word_dictionaries(word_query)
                bonus_val = div_info['points'] + len(word_query) if div_info['points'] > 0 else 0
                lookup_result = {
                    'word': word_query,
                    'length': len(word_query),
                    'word_list': div_info.get('word_list', 'NWL'),
                    'list_bonus': div_info.get('list_bonus', 0),
                    'div_points': div_info.get('div_points', div_info['points']),
                    'find_count': div_info['count'],
                    'max_count': div_info['max_count'],
                    'division': div_info['division'],
                    'max_divisions': div_info['max_divisions'],
                    'division_str': div_info['division_str'],
                    'base_points': div_info['base_points'],
                    'points': div_info['points'],
                    'max_points': div_info['max_points'],
                    'bonus_word_points': bonus_val,
                    'is_hard': is_hard,
                    'definition': definition,
                    'pronunciation': pronunciation,
                    'lists': dict_lists,
                    'is_new': is_word_in_new_lists(word_query)
                }

        # 4. Division Examples
        try:
            dict_name = request.args.get('dict', 'ALL')
            examples = td.get_division_examples(dict_name)
        except Exception:
            examples = {}

        return jsonify({
            'dict_totals': dict_totals,
            'dict_distributions': dict_distributions,
            'points_and_divisions': points_and_divisions,
            'list_bonuses': td.get_list_bonuses(),
            'lookup': lookup_result,
            'examples': examples
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/tools/word-chart/lookup', methods=['GET'])
def tools_word_chart_lookup():
    try:
        word_query = (request.args.get('word') or '').strip().upper()
        if not word_query:
            return jsonify({'error': 'Word parameter is required'}), 400
        if not getattr(word_validator, 'use_offensive_words', False) and word_query in getattr(word_validator, 'offensive_words', set()):
            return jsonify({'error': 'Word not found'}), 404
        import tally_divisions as td
        div_info = td.get_word_division_info(word_query)
        is_hard = td.is_word_hard_by_tally(word_query)
        definition, pronunciation = lookup_word_definition_and_pronunciation(word_query)
        dict_lists = get_word_dictionaries(word_query)
        bonus_val = div_info['points'] + len(word_query) if div_info['points'] > 0 else 0
        return jsonify({
            'word': word_query,
            'length': len(word_query),
            'word_list': div_info.get('word_list', 'NWL'),
            'list_bonus': div_info.get('list_bonus', 0),
            'div_points': div_info.get('div_points', div_info['points']),
            'find_count': div_info['count'],
            'max_count': div_info['max_count'],
            'division': div_info['division'],
            'max_divisions': div_info['max_divisions'],
            'division_str': div_info['division_str'],
            'base_points': div_info['base_points'],
            'points': div_info['points'],
            'max_points': div_info['max_points'],
            'bonus_word_points': bonus_val,
            'is_hard': is_hard,
            'definition': definition,
            'pronunciation': pronunciation,
            'lists': dict_lists,
            'is_new': is_word_in_new_lists(word_query)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/tools/random-words', methods=['GET'])
@login_required
def tools_random_words():
    try:
        word_validator.ensure_csw_loaded()
        import tally_divisions as td
        stats = td.get_word_stats()
        found_set = {str(k).upper() for k, v in (stats or {}).items() if v and v >= 1}

        dict_type = request.args.get('dictionary', 'ALL')
        dict_data = load_tools_dictionary(dict_type)
        dict_words = dict_data['words'] if dict_data else []
        found_dict_words = [w for w in dict_words if w.upper() in found_set]

        words_by_len = {}
        for w in found_dict_words:
            l = len(w)
            if l not in words_by_len:
                words_by_len[l] = []
            words_by_len[l].append(w)

        sampled = []
        used = set()
        for length in [5, 6, 7, 8, 9, 10]:
            source_set = [w for w in words_by_len.get(length, []) if w not in used]
            if source_set:
                pick = random.choice(source_set)
                sampled.append(pick)
                used.add(pick)
            else:
                remaining = [w for w in found_dict_words if w not in used]
                if remaining:
                    pick = random.choice(remaining)
                    sampled.append(pick)
                    used.add(pick)

        return jsonify({'words': sampled})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# --- Friends Management Routes ---

@app.route('/api/friends/add', methods=['POST'])
def add_friend():
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
    
    data = request.json
    friend_username = data.get('username')
    
    if not friend_username:
        return jsonify({'error': 'Username required'}), 400
    if friend_username == session['username']:
        return jsonify({'error': 'Cannot add yourself as a friend'}), 400
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        friend = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (friend_username,)).fetchone()
        
        if not friend:
            return jsonify({'error': 'User not found'}), 404
            
        # Check if already friends
        existing = conn.execute('SELECT 1 FROM friends WHERE user_id = ? AND friend_id = ?', 
                               (user[0], friend[0])).fetchone()
        if existing:
            return jsonify({'success': True, 'msg': 'Already friends'})
            
        conn.execute('INSERT INTO friends (user_id, friend_id) VALUES (?, ?)', (user[0], friend[0]))
        # Also add the reverse for mutual friendship? 
        # User said "populates the list of all the friends a user has"
        # Usually friendship is mutual. Let's make it mutual for simplicity in this app context.
        conn.execute('INSERT OR IGNORE INTO friends (user_id, friend_id) VALUES (?, ?)', (friend[0], user[0]))
        
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/friends/remove', methods=['POST'])
def remove_friend():
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
    
    data = request.json
    friend_username = data.get('username')
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        friend = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (friend_username,)).fetchone()
        
        if user and friend:
            conn.execute('DELETE FROM friends WHERE (user_id = ? AND friend_id = ?) OR (user_id = ? AND friend_id = ?)', 
                           (user[0], friend[0], friend[0], user[0]))
            conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/friends/status/<username>', methods=['GET'])
def get_friend_status(username):
    if 'username' not in session:
        return jsonify({'is_friend': False})
        
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        friend = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (username,)).fetchone()
        
        if not user or not friend:
            return jsonify({'is_friend': False})
            
        # Check both directions just in case of asymmetric legacy data
        existing = conn.execute('SELECT 1 FROM friends WHERE (user_id = ? AND friend_id = ?) OR (user_id = ? AND friend_id = ?)', 
                               (user[0], friend[0], friend[0], user[0])).fetchone()
        return jsonify({'is_friend': existing is not None})
    finally:
        conn.close()

@app.route('/api/friends/list', methods=['GET'])
def get_friends_list():
    if 'username' not in session:
        return jsonify({'error': 'Login required'}), 401
        
    # Mark user as online
    room_manager.update_presence(session.get('user_id'))
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        user = conn.execute('SELECT id FROM users WHERE username = ? COLLATE NOCASE', (session['username'],)).fetchone()
        if not user:
            session.clear()
            return jsonify({'error': 'User not found or banned'}), 401
        # Join with users to get usernames and avatars
        friends_rows = conn.execute('''
            SELECT u.id, u.username, u.avatar_url, u.rating, u.country_flag
            FROM friends f
            JOIN users u ON f.friend_id = u.id
            WHERE f.user_id = ?
        ''', (user['id'],)).fetchall()
        
        friends_data = []
        for row in friends_rows:
            f_dict = dict(row)
            # Get online status
            presence = room_manager.find_user_session(row['id'])
            f_dict['is_online'] = presence['is_online'] if presence else False
            f_dict['room_id'] = presence.get('room_id') if (presence and presence.get('is_online')) else None
            friends_data.append(f_dict)
            
        # USER REQUEST: Online first, then alphabetical among online, then alphabetical among offline
        friends_data.sort(key=lambda x: (not x.get('is_online', False), x.get('username', '').lower()))
        
        return jsonify({'friends': friends_data})
    finally:
        conn.close()

# --- FORUM ENDPOINTS ---

forum_viewers_lock = threading.Lock()
forum_viewers = {}  # {viewer_key: timestamp}

def get_current_forum_viewer_id():
    uid = session.get('user_id')
    if uid:
        return f"user_{uid}"
    vid = request.args.get('viewer_id') or request.form.get('viewer_id')
    if vid:
        return f"vid_{vid}"
    ip = request.headers.get('X-Forwarded-For', request.remote_addr or 'unknown').split(',')[0].strip()
    return f"ip_{ip}"

def record_forum_viewer(viewer_id=None):
    if not viewer_id:
        viewer_id = get_current_forum_viewer_id()
    if viewer_id:
        with forum_viewers_lock:
            forum_viewers[str(viewer_id)] = time.time()

def remove_forum_viewer(viewer_id=None):
    if not viewer_id:
        viewer_id = get_current_forum_viewer_id()
    if viewer_id:
        with forum_viewers_lock:
            forum_viewers.pop(str(viewer_id), None)

def get_forum_viewers_count():
    with forum_viewers_lock:
        now = time.time()
        stale = [k for k, ts in forum_viewers.items() if (now - ts) >= 45]
        for k in stale:
            del forum_viewers[k]
        return len(forum_viewers)

@app.route('/api/forum/heartbeat', methods=['GET', 'POST'])
def forum_heartbeat():
    record_forum_viewer()
    return jsonify({
        'viewers_count': max(1, get_forum_viewers_count())
    })

@app.route('/api/forum/leave', methods=['GET', 'POST'])
def forum_leave():
    remove_forum_viewer()
    return jsonify({
        'ok': True,
        'viewers_count': get_forum_viewers_count()
    })

@app.route('/api/forum/categories', methods=['GET'])
def get_forum_categories():
    record_forum_viewer()
    since_param = request.args.get('since')
    cutoff_dt_str = None
    if since_param:
        try:
            clean_since = since_param.replace('Z', '+00:00')
            dt = datetime.datetime.fromisoformat(clean_since)
            cutoff_dt_str = dt.astimezone(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            cutoff_dt_str = None

    if not cutoff_dt_str:
        # Default to 12:00 AM UTC today
        cutoff_dt_str = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d 00:00:00')

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Include last_content_at and posts_today_count since 12:00 AM
        query = '''
            SELECT c.*, 
                   (SELECT MAX(ts) FROM (
                       SELECT MAX(timestamp) as ts FROM forum_posts fp WHERE fp.category_id = c.id
                       UNION ALL
                       SELECT MAX(fc.timestamp) as ts FROM forum_comments fc 
                       JOIN forum_posts fp2 ON fc.post_id = fp2.id 
                       WHERE fp2.category_id = c.id
                   )) as last_content_at,
                   (
                       SELECT COUNT(*) FROM (
                           SELECT id, timestamp FROM forum_posts fp WHERE fp.category_id = c.id
                           UNION ALL
                           SELECT fc.id, fc.timestamp FROM forum_comments fc 
                           JOIN forum_posts fp2 ON fc.post_id = fp2.id 
                           WHERE fp2.category_id = c.id
                       )
                       WHERE timestamp >= ?
                   ) as posts_today_count
            FROM forum_categories c
        '''
        rows = conn.execute(query, (cutoff_dt_str,)).fetchall()
        categories = []
        for row in rows:
            d = dict(row)
            d['posts_today_count'] = int(d.get('posts_today_count') or 0)
            if d['last_content_at']:
                # Ensure it has Z for UTC parsing
                if ' ' in d['last_content_at'] and 'Z' not in d['last_content_at']:
                    d['last_content_at'] = d['last_content_at'].replace(' ', 'T') + 'Z'
            else:
                # Fallback to a very old date so new users don't see unread indicators for empty cats
                d['last_content_at'] = '2000-01-01T00:00:00Z'
            short_desc = "Share your ideas for improving Morpheme."
            long_desc = "Share your ideas for improving Morpheme! You can like 👍 or dislike 👎 suggestions and replies to show how favorable an idea is. A decision of the mods will be made based on the level of its popularity, and favorable features may be added in the future."
            if str(d.get('name', '')).strip().lower() in ('suggestions', 'suggestions/ideas') or d.get('id') == 6:
                d['description'] = short_desc
                d['header_description'] = long_desc
            else:
                d['header_description'] = d.get('description', '')
            categories.append(d)

        # Canonical category ordering with Complaints placed under Suggestions
        ORDER_MAP = {
            'general': 1,
            'tips, tricks, and strategies': 2,
            'screenshots': 3,
            'screenshots/recordings': 3,
            'introduce yourself': 4,
            'news': 5,
            'suggestions/ideas': 6,
            'suggestions': 6,
            'questions': 7,
            'complaints': 8,
            'bugs/errors': 9,
        }
        categories.sort(key=lambda c: ORDER_MAP.get(str(c.get('name', '')).strip().lower(), 99))
        return jsonify({
            'categories': categories,
            'viewers_count': max(1, get_forum_viewers_count())
        })
    finally:
        conn.close()

def parse_image_urls(val):
    if not val:
        return []
    val_str = str(val).strip()
    if val_str.startswith('['):
        try:
            urls = json.loads(val_str)
            if isinstance(urls, list):
                return [u for u in urls if isinstance(u, str) and u.strip()]
        except Exception:
            pass
    if ',' in val_str:
        return [u.strip() for u in val_str.split(',') if u.strip()]
    return [val_str] if val_str else []

def get_next_category_post_number(category_id, conn):
    """Returns the next sequential post number in this category across both threads and comments."""
    row = conn.execute('''
        SELECT COALESCE(MAX(num), 0) + 1 FROM (
            SELECT MAX(post_number) AS num FROM forum_posts WHERE category_id = ?
            UNION ALL
            SELECT MAX(c.post_number) AS num FROM forum_comments c JOIN forum_posts p ON c.post_id = p.id WHERE p.category_id = ?
        )
    ''', (category_id, category_id)).fetchone()
    return row[0] if row and row[0] else 1

def get_visible_category_post_ids(conn, category_ids):
    """Return set of post IDs currently visible (top 200) in each of the given categories."""
    visible_ids = set()
    for cid in set(c for c in category_ids if c is not None):
        rows = conn.execute('''
            SELECT p.id,
                   COALESCE((SELECT MAX(timestamp) FROM forum_comments WHERE post_id = p.id), p.timestamp) as last_activity
            FROM forum_posts p
            WHERE p.category_id = ?
            ORDER BY COALESCE(p.is_pinned, 0) DESC, last_activity DESC
            LIMIT 200
        ''', (cid,)).fetchall()
        for r in rows:
            visible_ids.add(r[0])
    return visible_ids

@app.route('/api/forum/posts/<int:category_id>', methods=['GET'])
def get_forum_posts(category_id):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute('''
            SELECT p.*, u.username, u.avatar_url, u.country_flag, COALESCE(u.rating, 1200) as rating,
            (SELECT COUNT(*) FROM forum_comments WHERE post_id = p.id) as comment_count,
            COALESCE((SELECT MAX(timestamp) FROM forum_comments WHERE post_id = p.id), p.timestamp) as last_activity,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id AND comment_id = 0 AND reaction_type = 'like') as likes,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id AND comment_id = 0 AND reaction_type = 'dislike') as dislikes
            FROM forum_posts p
            JOIN users u ON p.user_id = u.id
            WHERE p.category_id = ?
            ORDER BY COALESCE(p.is_pinned, 0) DESC, last_activity DESC
            LIMIT 200
        ''', (category_id,)).fetchall()
        posts = []
        for r in rows:
            d = dict(r)
            d['is_pinned'] = bool(d.get('is_pinned', 0))
            d['is_closed'] = (d.get('comment_count', 0) >= 499)
            d['likes'] = d.get('likes') or 0
            d['dislikes'] = d.get('dislikes') or 0
            urls = parse_image_urls(d.get('image_url'))
            d['image_urls'] = urls
            d['image_url'] = urls[0] if urls else None
            posts.append(d)
        return jsonify({'posts': posts})
    finally:
        conn.close()

@app.route('/api/forum/posts/user/<username>', methods=['GET'])
def get_forum_user_posts(username):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Fetch posts created by user
        posts_rows = conn.execute('''
            SELECT 'post' as type, p.id as id, p.id as post_id, p.category_id, p.title, p.content, p.image_url, p.timestamp, p.post_number,
            (SELECT COUNT(*) FROM forum_comments WHERE post_id = p.id) as comment_count,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id AND comment_id = 0 AND reaction_type = 'like') as likes,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id AND comment_id = 0 AND reaction_type = 'dislike') as dislikes,
            u.username, u.avatar_url, u.country_flag, COALESCE(u.rating, 1200) as rating
            FROM forum_posts p
            JOIN users u ON p.user_id = u.id
            WHERE LOWER(u.username) = LOWER(?)
            ORDER BY p.timestamp DESC
            LIMIT 100
        ''', (username,)).fetchall()

        # Fetch comments made by user
        comments_rows = conn.execute('''
            SELECT 'comment' as type, c.id as id, c.post_id as post_id, p.category_id, p.title, c.content, c.image_url, c.timestamp, c.post_number,
            0 as comment_count,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = c.post_id AND comment_id = c.id AND reaction_type = 'like') as likes,
            (SELECT COUNT(*) FROM forum_reactions WHERE post_id = c.post_id AND comment_id = c.id AND reaction_type = 'dislike') as dislikes,
            u.username, u.avatar_url, u.country_flag, COALESCE(u.rating, 1200) as rating
            FROM forum_comments c
            JOIN forum_posts p ON c.post_id = p.id
            JOIN users u ON c.user_id = u.id
            WHERE LOWER(u.username) = LOWER(?)
            ORDER BY c.timestamp DESC
            LIMIT 100
        ''', (username,)).fetchall()

        posts = []
        for row in posts_rows:
            d = dict(row)
            d['likes'] = d.get('likes') or 0
            d['dislikes'] = d.get('dislikes') or 0
            urls = parse_image_urls(d.get('image_url'))
            d['image_urls'] = urls
            d['image_url'] = urls[0] if urls else None
            posts.append(d)

        comments = []
        for row in comments_rows:
            d = dict(row)
            d['likes'] = d.get('likes') or 0
            d['dislikes'] = d.get('dislikes') or 0
            urls = parse_image_urls(d.get('image_url'))
            d['image_urls'] = urls
            d['image_url'] = urls[0] if urls else None
            comments.append(d)
        
        print(f"[Forum] User search for '{username}' found {len(posts)} threads and {len(comments)} replies.")
        
        # Combine and sort by timestamp DESC, keeping only posts/threads still visible in their category
        all_items = posts + comments
        all_items.sort(key=lambda x: x['timestamp'] or '', reverse=True)
        visible_ids = get_visible_category_post_ids(conn, [it.get('category_id') for it in all_items])
        all_items = [it for it in all_items if it.get('post_id') in visible_ids][:500]
        
        res = jsonify({'posts': all_items})
        res.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        res.headers["Pragma"] = "no-cache"
        res.headers["Expires"] = "0"
        return res

    finally:
        conn.close()

@app.route('/api/forum/post/<int:post_id>', methods=['GET'])
def get_forum_post_detail(post_id):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        post = conn.execute('''
            SELECT p.*, u.username, u.avatar_url, u.country_flag, COALESCE(u.rating, 1200) as rating,
            (SELECT name FROM forum_categories WHERE id = p.category_id) as category_name
            FROM forum_posts p
            JOIN users u ON p.user_id = u.id
            WHERE p.id = ?
        ''', (post_id,)).fetchone()
        
        if not post:
            return jsonify({'error': 'Post not found'}), 404

        if post['id'] not in get_visible_category_post_ids(conn, [post['category_id']]):
            return jsonify({'error': 'This thread is no longer visible in its category.'}), 403
            
        comments = conn.execute('''
            SELECT c.*, u.username, u.avatar_url, u.country_flag, COALESCE(u.rating, 1200) as rating
            FROM forum_comments c
            JOIN users u ON c.user_id = u.id
            WHERE c.post_id = ?
            ORDER BY c.timestamp DESC
        ''', (post_id,)).fetchall()

        post_dict = dict(post)
        post_dict['is_pinned'] = bool(post_dict.get('is_pinned', 0))
        p_urls = parse_image_urls(post_dict.get('image_url'))
        post_dict['image_urls'] = p_urls
        post_dict['image_url'] = p_urls[0] if p_urls else None

        comments_list = []
        for c in comments:
            cd = dict(c)
            c_urls = parse_image_urls(cd.get('image_url'))
            cd['image_urls'] = c_urls
            cd['image_url'] = c_urls[0] if c_urls else None
            comments_list.append(cd)

        # Build post_lookup for all @username #NUM or #NUM references in post and comments
        cat_id = post_dict.get('category_id')
        all_contents = [post_dict.get('content', '') or ''] + [(c.get('content', '') or '') for c in comments_list]
        mentioned_nums = set()
        for txt in all_contents:
            if txt:
                for match in re.finditer(r'(?:[@&][A-Za-z0-9_]+\s*(?:[pP]#|#)|[pP]#)(\d+)\b', txt):
                    try:
                        mentioned_nums.add(int(match.group(1)))
                    except (ValueError, TypeError):
                        pass

        post_lookup = {}
        if mentioned_nums and cat_id:
            placeholders = ','.join('?' for _ in mentioned_nums)
            num_list = list(mentioned_nums)
            p_rows = conn.execute(f'''
                SELECT p.id, p.category_id, p.post_number, p.title, p.content, p.timestamp, p.image_url,
                       u.username, u.avatar_url, u.country_flag
                FROM forum_posts p
                JOIN users u ON p.user_id = u.id
                WHERE p.category_id = ? AND p.post_number IN ({placeholders})
            ''', [cat_id] + num_list).fetchall()
            for r in p_rows:
                r_urls = parse_image_urls(r['image_url'])
                p_item = {
                    'type': 'post',
                    'item_id': r['id'],
                    'thread_id': r['id'],
                    'category_id': r['category_id'],
                    'post_number': r['post_number'],
                    'title': r['title'],
                    'content': r['content'],
                    'username': r['username'],
                    'avatar_url': r['avatar_url'],
                    'country_flag': r['country_flag'],
                    'timestamp': r['timestamp'],
                    'image_urls': r_urls,
                    'image_url': r_urls[0] if r_urls else None
                }
                post_lookup[f"p#{r['post_number']}"] = p_item
                post_lookup[f"#{r['post_number']}"] = p_item

            c_rows = conn.execute(f'''
                SELECT c.id, c.post_id, c.post_number, p.category_id, p.title, c.content, c.timestamp, c.image_url,
                       u.username, u.avatar_url, u.country_flag
                FROM forum_comments c
                JOIN forum_posts p ON c.post_id = p.id
                JOIN users u ON c.user_id = u.id
                WHERE p.category_id = ? AND c.post_number IN ({placeholders})
            ''', [cat_id] + num_list).fetchall()
            for r in c_rows:
                r_urls = parse_image_urls(r['image_url'])
                c_item = {
                    'type': 'comment',
                    'item_id': r['id'],
                    'thread_id': r['post_id'],
                    'category_id': r['category_id'],
                    'post_number': r['post_number'],
                    'title': r['title'],
                    'content': r['content'],
                    'username': r['username'],
                    'avatar_url': r['avatar_url'],
                    'country_flag': r['country_flag'],
                    'timestamp': r['timestamp'],
                    'image_urls': r_urls,
                    'image_url': r_urls[0] if r_urls else None
                }
                post_lookup[f"p#{r['post_number']}"] = c_item
                post_lookup[f"#{r['post_number']}"] = c_item

        user_bookmark = None
        if 'user_id' in session and not session.get('is_guest'):
            bm_row = conn.execute('''
                SELECT target_post_number, target_comment_id
                FROM forum_thread_bookmarks
                WHERE user_id = ? AND post_id = ?
            ''', (session['user_id'], post_id)).fetchone()
            if bm_row:
                user_bookmark = {
                    'target_post_number': bm_row['target_post_number'],
                    'target_comment_id': bm_row['target_comment_id']
                }

        is_closed = (len(comments_list) >= 499)
        post_dict['is_closed'] = is_closed
        post_dict['total_posts'] = 1 + len(comments_list)

        # Fetch reaction counts for thread post (comment_id=0) and all comments
        try:
            reaction_counts = conn.execute('''
                SELECT comment_id,
                       SUM(CASE WHEN reaction_type = 'like' THEN 1 ELSE 0 END) AS likes,
                       SUM(CASE WHEN reaction_type = 'dislike' THEN 1 ELSE 0 END) AS dislikes
                FROM forum_reactions
                WHERE post_id = ?
                GROUP BY comment_id
            ''', (post_id,)).fetchall()
            counts_map = {r['comment_id']: {'likes': r['likes'] or 0, 'dislikes': r['dislikes'] or 0} for r in reaction_counts}
        except Exception as e:
            print(f"[Forum] Error fetching reaction counts: {e}")
            counts_map = {}

        user_reactions_map = {}
        if 'user_id' in session and not session.get('is_guest'):
            try:
                u_reactions = conn.execute('''
                    SELECT comment_id, reaction_type
                    FROM forum_reactions
                    WHERE post_id = ? AND user_id = ?
                ''', (post_id, session['user_id'])).fetchall()
                user_reactions_map = {r['comment_id']: r['reaction_type'] for r in u_reactions}
            except Exception as e:
                print(f"[Forum] Error fetching user reactions: {e}")
                user_reactions_map = {}

        post_dict['likes'] = counts_map.get(0, {}).get('likes', 0)
        post_dict['dislikes'] = counts_map.get(0, {}).get('dislikes', 0)
        post_dict['user_reaction'] = user_reactions_map.get(0)

        for cd in comments_list:
            c_id = cd['id']
            cd['likes'] = counts_map.get(c_id, {}).get('likes', 0)
            cd['dislikes'] = counts_map.get(c_id, {}).get('dislikes', 0)
            cd['user_reaction'] = user_reactions_map.get(c_id)

        response_data = {
            'post': post_dict,
            'comments': comments_list,
            'post_lookup': post_lookup,
            'sorting': 'newest_first',
            'user_bookmark': user_bookmark,
            'is_closed': is_closed
        }
        res = jsonify(response_data)
        res.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        res.headers["Pragma"] = "no-cache"
        res.headers["Expires"] = "0"
        return res
    finally:
        conn.close()

@app.route('/api/forum/locate_post', methods=['GET'])
def locate_forum_post():
    cat_id = request.args.get('category_id', type=int)
    p_num = request.args.get('post_number', type=int)
    if not cat_id or not p_num:
        return jsonify({'found': False, 'error': 'Missing parameters'}), 400
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        p_row = conn.execute('SELECT id, category_id, post_number, title FROM forum_posts WHERE category_id = ? AND post_number = ?', (cat_id, p_num)).fetchone()
        if p_row:
            return jsonify({
                'found': True,
                'type': 'post',
                'item_id': p_row['id'],
                'thread_id': p_row['id'],
                'category_id': p_row['category_id'],
                'post_number': p_row['post_number'],
                'title': p_row['title']
            })
        c_row = conn.execute('''
            SELECT c.id, c.post_id, c.post_number, p.category_id, p.title
            FROM forum_comments c
            JOIN forum_posts p ON c.post_id = p.id
            WHERE p.category_id = ? AND c.post_number = ?
        ''', (cat_id, p_num)).fetchone()
        if c_row:
            return jsonify({
                'found': True,
                'type': 'comment',
                'item_id': c_row['id'],
                'thread_id': c_row['post_id'],
                'category_id': c_row['category_id'],
                'post_number': c_row['post_number'],
                'title': c_row['title']
            })
        return jsonify({'found': False})
    finally:
        conn.close()

@app.route('/api/forum/post/delete/<int:post_id>', methods=['POST'])
def delete_forum_post(post_id):
    if not session.get('username') or not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('DELETE FROM forum_responders WHERE post_id = ?', (post_id,))
        conn.execute('DELETE FROM forum_reactions WHERE post_id = ?', (post_id,))
        conn.execute('DELETE FROM forum_thread_bookmarks WHERE post_id = ?', (post_id,))
        conn.execute('DELETE FROM forum_comments WHERE post_id = ?', (post_id,))
        conn.execute('DELETE FROM forum_posts WHERE id = ?', (post_id,))
        conn.commit()
        return jsonify({'success': True, 'message': 'Post and associated comments deleted.'})
    except Exception as e:
        print(f"Error deleting forum post: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/comment/delete/<int:comment_id>', methods=['POST'])
def delete_forum_comment(comment_id):
    if not session.get('username') or not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('DELETE FROM forum_responders WHERE comment_id = ?', (comment_id,))
        conn.execute('DELETE FROM forum_reactions WHERE comment_id = ?', (comment_id,))
        conn.execute('DELETE FROM forum_thread_bookmarks WHERE target_comment_id = ?', (comment_id,))
        conn.execute('DELETE FROM forum_comments WHERE id = ?', (comment_id,))
        conn.commit()
        return jsonify({'success': True, 'message': 'Comment deleted.'})
    except Exception as e:
        print(f"Error deleting forum comment: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/post/pin/<int:post_id>', methods=['POST'])
def pin_forum_post(post_id):
    if not session.get('username') or not is_mod(session.get('username')):
        return jsonify({'error': 'Unauthorized'}), 403

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cur = conn.execute('SELECT is_pinned FROM forum_posts WHERE id = ?', (post_id,))
        row = cur.fetchone()
        if not row:
            return jsonify({'error': 'Post not found'}), 404
        current_pinned = row[0] or 0
        new_pinned = 0 if current_pinned == 1 else 1
        conn.execute('UPDATE forum_posts SET is_pinned = ? WHERE id = ?', (new_pinned, post_id))
        conn.commit()
        return jsonify({'success': True, 'is_pinned': bool(new_pinned)})
    except Exception as e:
        print(f"Error toggling forum post pin: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/post/<int:post_id>/bookmark', methods=['POST'])
def toggle_forum_bookmark(post_id):
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'error': 'Registered users only'}), 403

    user_id = session['user_id']
    data = request.get_json(silent=True) or request.form or {}
    try:
        target_post_number = int(data.get('target_post_number', 1))
    except (ValueError, TypeError):
        target_post_number = 1

    target_comment_id = data.get('target_comment_id')
    try:
        target_comment_id = int(target_comment_id) if target_comment_id is not None and str(target_comment_id).strip() != '' else None
    except (ValueError, TypeError):
        target_comment_id = None

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Check if thread exists
        thread = conn.execute('SELECT id FROM forum_posts WHERE id = ?', (post_id,)).fetchone()
        if not thread:
            return jsonify({'error': 'Thread not found'}), 404

        # Check existing bookmark
        existing = conn.execute('''
            SELECT target_post_number, target_comment_id
            FROM forum_thread_bookmarks
            WHERE user_id = ? AND post_id = ?
        ''', (user_id, post_id)).fetchone()

        if existing and existing['target_post_number'] == target_post_number and existing['target_comment_id'] == target_comment_id:
            # Clicking the already-bookmarked post removes the bookmark
            conn.execute('DELETE FROM forum_thread_bookmarks WHERE user_id = ? AND post_id = ?', (user_id, post_id))
            conn.commit()
            return jsonify({'success': True, 'bookmarked': False, 'message': 'Bookmark removed'})
        else:
            # Set or update bookmark
            conn.execute('''
                INSERT OR REPLACE INTO forum_thread_bookmarks (user_id, post_id, target_post_number, target_comment_id, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ''', (user_id, post_id, target_post_number, target_comment_id))
            conn.commit()
            return jsonify({
                'success': True,
                'bookmarked': True,
                'target_post_number': target_post_number,
                'target_comment_id': target_comment_id,
                'message': 'Bookmark saved'
            })
    except Exception as e:
        print(f"Error saving forum thread bookmark: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/post/<int:post_id>/react', methods=['POST'])
def toggle_forum_reaction(post_id):
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'error': 'Registered users only'}), 403

    user_id = session['user_id']
    data = request.get_json(silent=True) or request.form or {}
    reaction = (data.get('reaction') or '').strip().lower()
    if reaction not in ('like', 'dislike'):
        return jsonify({'error': 'Invalid reaction type'}), 400

    raw_comment_id = data.get('comment_id')
    try:
        comment_id = int(raw_comment_id) if raw_comment_id is not None and str(raw_comment_id).strip() != '' else 0
    except (ValueError, TypeError):
        comment_id = 0

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Verify thread exists
        thread = conn.execute('SELECT id, user_id FROM forum_posts WHERE id = ?', (post_id,)).fetchone()
        if not thread:
            return jsonify({'error': 'Thread not found'}), 404

        # If comment_id > 0, verify comment exists and belongs to post
        if comment_id > 0:
            comment = conn.execute('SELECT id, user_id FROM forum_comments WHERE id = ? AND post_id = ?', (comment_id, post_id)).fetchone()
            if not comment:
                return jsonify({'error': 'Comment not found'}), 404
            if comment['user_id'] == user_id:
                return jsonify({'error': 'You cannot like or dislike your own post.'}), 400
        else:
            if thread['user_id'] == user_id:
                return jsonify({'error': 'You cannot like or dislike your own post.'}), 400

        # Check existing reaction
        existing = conn.execute('''
            SELECT reaction_type FROM forum_reactions
            WHERE user_id = ? AND post_id = ? AND comment_id = ?
        ''', (user_id, post_id, comment_id)).fetchone()

        if existing and existing['reaction_type'] == reaction:
            # Clicking the same reaction again removes it (toggle off)
            conn.execute('''
                DELETE FROM forum_reactions
                WHERE user_id = ? AND post_id = ? AND comment_id = ?
            ''', (user_id, post_id, comment_id))
            user_reaction = None
        else:
            # Upsert new reaction (or switch from like to dislike / vice versa)
            conn.execute('''
                INSERT INTO forum_reactions (user_id, post_id, comment_id, reaction_type, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id, post_id, comment_id) DO UPDATE SET
                    reaction_type = excluded.reaction_type,
                    created_at = CURRENT_TIMESTAMP
            ''', (user_id, post_id, comment_id, reaction))
            user_reaction = reaction

        conn.commit()

        # Query updated counts
        counts = conn.execute('''
            SELECT
                SUM(CASE WHEN reaction_type = 'like' THEN 1 ELSE 0 END) AS likes,
                SUM(CASE WHEN reaction_type = 'dislike' THEN 1 ELSE 0 END) AS dislikes
            FROM forum_reactions
            WHERE post_id = ? AND comment_id = ?
        ''', (post_id, comment_id)).fetchone()

        likes = (counts['likes'] or 0) if counts else 0
        dislikes = (counts['dislikes'] or 0) if counts else 0

        return jsonify({
            'success': True,
            'post_id': post_id,
            'comment_id': comment_id,
            'user_reaction': user_reaction,
            'likes': likes,
            'dislikes': dislikes
        })
    except Exception as e:
        print(f"Error toggling forum reaction: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

def extract_forum_mentions(text):
    """
    Extracts all (@username, post_number_or_none) mentions from text.
    Matches:
      @username p#123 / @username P#123
      @username #123 (legacy)
      @username
    Avoids matching email addresses (e.g. foo@bar.com).
    """
    if not text:
        return []
    pattern = re.compile(r'(?<![\w.])[@&]([A-Za-z0-9_]+)(?:\s*(?:[pP]#|#)(\d+))?')
    matches = []
    for m in pattern.finditer(text):
        uname = m.group(1)
        pnum = int(m.group(2)) if m.group(2) else None
        matches.append((uname, pnum))
    return matches

def process_forum_mentions(conn, text, post_id, comment_id, cat_id, cat_name, fallback_post_num, responder_user_id, responder_username):
    mentions = extract_forum_mentions(text)
    if not mentions:
        return
    seen_recipients = set()
    for target_uname, tagged_pnum in mentions:
        u_row = conn.execute('SELECT id, username FROM users WHERE LOWER(username) = LOWER(?)', (target_uname,)).fetchone()
        if u_row:
            recip_id = u_row[0]
            recip_name = u_row[1]
            if recip_id in seen_recipients or recip_id == responder_user_id:
                continue
            seen_recipients.add(recip_id)
            actual_num = int(tagged_pnum) if tagged_pnum else fallback_post_num
            conn.execute('''
                INSERT INTO forum_responders (
                    recipient_id, responder_id, post_id, comment_id,
                    category_id, category_name, post_number,
                    recipient_username, responder_username, content, is_clicked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            ''', (recip_id, responder_user_id, post_id, comment_id, cat_id, cat_name, actual_num, recip_name, responder_username, text))
            conn.execute('''
                DELETE FROM forum_responders
                WHERE recipient_id = ?
                  AND id NOT IN (
                      SELECT id FROM forum_responders
                      WHERE recipient_id = ?
                      ORDER BY timestamp DESC, id DESC
                      LIMIT 100
                  )
            ''', (recip_id, recip_id))

@app.route('/api/forum/posts', methods=['POST'])
def create_forum_post():
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'error': 'Forum access is restricted to registered members only. Please sign up or login to participate!'}), 403
        
    client_ip = get_client_ip(request)
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(session['user_id'], client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Temporary restriction'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.\nReason: {r_text}', 'timed_out': True, 'remaining': rem_str}), 403

    data = request.form
    category_id = data.get('category_id')
    title = (data.get('title') or '').strip()[:100]
    content = (data.get('content') or '').strip()[:2000]
    
    if not category_id or not title or not content:
        return jsonify({'error': 'Missing fields'}), 400

    text_to_moderate = f"Title: {title}\nContent: {content}"

    # Anti-Spam & Duplicate Check
    is_blocked, spam_msg, is_penalty = check_flood_and_spam(session['user_id'], client_ip, text_to_moderate, context='forum')
    if is_blocked:
        if is_penalty:
            apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=spam_msg)
        return jsonify({'error': spam_msg}), 400
        
    upload_files = []
    for key in ['images', 'image', 'images[]']:
        for f in request.files.getlist(key):
            if f and f.filename != '' and allowed_file(f.filename):
                if f not in upload_files:
                    upload_files.append(f)
    upload_files = upload_files[:6]

    saved_urls = []
    
    for idx, file in enumerate(upload_files):
        ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'jpg'
        image_bytes = file.read()
        file.seek(0)
        
        mod_text = text_to_moderate if idx == 0 else ""
        moderation_res = moderate_content(text=mod_text, image_bytes=image_bytes, mime_type=ext)
        if moderation_res.get("inappropriate"):
            reason = f"Inappropriate forum post image: {moderation_res.get('reason')}"
            penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({'error': f"Inappropriate content detected in image #{idx+1}: {moderation_res.get('reason')}.{dur_msg}"}), 400

        import uuid
        filename = f"{uuid.uuid4()}.{ext}"
        file.save(os.path.join(app.config['FORUM_UPLOAD_FOLDER'], filename))
        saved_urls.append(f"/static/uploads/forum/{filename}")

    if not upload_files:
        moderation_res = moderate_content(text=text_to_moderate)
        if moderation_res.get("inappropriate"):
            reason = f"Inappropriate forum post: {moderation_res.get('reason')}"
            penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({'error': f"Inappropriate content detected: {moderation_res.get('reason')}.{dur_msg}"}), 400

    image_url_db = json.dumps(saved_urls) if saved_urls else None

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        # [Restriction]: Only mods can post in 'News'
        cur = conn.execute('SELECT name FROM forum_categories WHERE id = ?', (category_id,))
        cat_row = cur.fetchone()
        if cat_row and cat_row[0] == "News" and not is_mod(session['username']):
            return jsonify({'error': 'Only moderators can post in the News category.'}), 403
            
        # Calculate sequential post_number for this category starting at 1
        cur_num = get_next_category_post_number(category_id, conn)
        cursor = conn.execute('''
            INSERT INTO forum_posts (category_id, user_id, title, content, image_url, post_number)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (category_id, session['user_id'], title, content, image_url_db, cur_num))
        new_post_id = cursor.lastrowid
        conn.execute('''
            UPDATE users SET total_forum_posts = COALESCE(total_forum_posts, 0) + 1 WHERE id = ?
        ''', (session['user_id'],))

        # Tagging: Process any @mentions in new thread content
        cat_name = cat_row[0] if cat_row else "General"
        process_forum_mentions(
            conn=conn,
            text=content,
            post_id=new_post_id,
            comment_id=None,
            cat_id=category_id,
            cat_name=cat_name,
            fallback_post_num=cur_num,
            responder_user_id=session['user_id'],
            responder_username=session.get('username') or 'Anonymous'
        )

        conn.commit()
        return jsonify({'success': True, 'post_id': new_post_id, 'post_number': cur_num})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/comments', methods=['POST'])
def create_forum_comment():
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'error': 'Registered users only'}), 403
        
    client_ip = get_client_ip(request)
    is_to, _, rem_str, _, _, reason_val = check_user_timeout(session['user_id'], client_ip=client_ip)
    if is_to:
        r_text = reason_val or 'Temporary restriction'
        return jsonify({'error': f'You are currently timed out for another {rem_str}.\nReason: {r_text}', 'timed_out': True, 'remaining': rem_str}), 403

    data = request.form
    post_id = data.get('post_id')
    content = (data.get('content') or '').strip()[:2000]
    
    if not post_id or not content:
        return jsonify({'error': 'Missing fields'}), 400

    # Anti-Spam & Duplicate Check
    is_blocked, spam_msg, is_penalty = check_flood_and_spam(session['user_id'], client_ip, content, context='forum')
    if is_blocked:
        if is_penalty:
            apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=spam_msg)
        return jsonify({'error': spam_msg}), 400
        
    upload_files = []
    for key in ['images', 'image', 'images[]']:
        for f in request.files.getlist(key):
            if f and f.filename != '' and allowed_file(f.filename):
                if f not in upload_files:
                    upload_files.append(f)
    upload_files = upload_files[:6]

    saved_urls = []
    for idx, file in enumerate(upload_files):
        ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'jpg'
        image_bytes = file.read()
        file.seek(0)
        
        mod_text = content if idx == 0 else ""
        moderation_res = moderate_content(text=mod_text, image_bytes=image_bytes, mime_type=ext)
        if moderation_res.get("inappropriate"):
            reason = f"Inappropriate forum reply image: {moderation_res.get('reason')}"
            penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({'error': f"Inappropriate content detected in image #{idx+1}: {moderation_res.get('reason')}.{dur_msg}"}), 400

        import uuid
        filename = f"reply_{uuid.uuid4()}.{ext}"
        file.save(os.path.join(app.config['FORUM_UPLOAD_FOLDER'], filename))
        saved_urls.append(f"/static/uploads/forum/{filename}")

    if not upload_files:
        moderation_res = moderate_content(text=content)
        if moderation_res.get("inappropriate"):
            reason = f"Inappropriate forum reply: {moderation_res.get('reason')}"
            penalty = apply_automated_penalty(session['user_id'], session.get('username'), client_ip, reason=reason)
            dur_msg = f" You have been placed on timeout for {penalty['duration_str']}." if penalty else ""
            return jsonify({'error': f"Inappropriate content detected: {moderation_res.get('reason')}.{dur_msg}"}), 400

    image_url_db = json.dumps(saved_urls) if saved_urls else None

    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        # Fetch category_id of parent thread to assign category-wide sequential post_number
        p_row = conn.execute('''
            SELECT p.id, p.category_id, p.post_number, c.name as category_name
            FROM forum_posts p
            JOIN forum_categories c ON p.category_id = c.id
            WHERE p.id = ?
        ''', (post_id,)).fetchone()
        if not p_row:
            return jsonify({'error': 'Thread not found'}), 404

        # Enforce 500-post thread limit: 1 root post + 499 comments = 500 total posts
        comment_count = conn.execute('SELECT COUNT(*) FROM forum_comments WHERE post_id = ?', (post_id,)).fetchone()[0]
        if comment_count >= 499:
            return jsonify({'error': 'This thread has reached the maximum limit of 500 posts and is closed to further replies.'}), 400

        cat_id = p_row[1] or 1
        cat_name = p_row[3] or "General"
        p_num = p_row[2] or 1

        comment_post_num = get_next_category_post_number(cat_id, conn)

        cur_c = conn.execute('''
            INSERT INTO forum_comments (post_id, user_id, content, image_url, post_number)
            VALUES (?, ?, ?, ?, ?)
        ''', (post_id, session['user_id'], content, image_url_db, comment_post_num))
        comment_id = cur_c.lastrowid
        conn.execute('''
            UPDATE users SET total_forum_posts = COALESCE(total_forum_posts, 0) + 1 WHERE id = ?
        ''', (session['user_id'],))

        # Check for responder mentions: e.g. @username or @username #123
        process_forum_mentions(
            conn=conn,
            text=content,
            post_id=post_id,
            comment_id=comment_id,
            cat_id=cat_id,
            cat_name=cat_name,
            fallback_post_num=comment_post_num,
            responder_user_id=session['user_id'],
            responder_username=session.get('username') or 'Anonymous'
        )

        conn.commit()
        return jsonify({'success': True, 'comment_id': comment_id, 'post_number': comment_post_num})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/forum/responders', methods=['GET'])
def get_forum_responders():
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'responders': [], 'has_unseen': False, 'unseen_count': 0})
    user_id = session['user_id']
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute('''
            SELECT r.*, u.avatar_url as responder_avatar, u.country_flag as responder_flag,
                   p.category_id as post_category_id
            FROM forum_responders r
            JOIN users u ON r.responder_id = u.id
            LEFT JOIN forum_posts p ON r.post_id = p.id
            WHERE r.recipient_id = ?
            ORDER BY r.timestamp DESC
            LIMIT 100
        ''', (user_id,)).fetchall()

        visible_ids = get_visible_category_post_ids(conn, [r['post_category_id'] for r in rows if r['post_category_id'] is not None])

        resp_list = []
        for r in rows:
            d = dict(r)
            if d.get('post_id') in visible_ids:
                resp_list.append(d)

        has_unseen = any(
            (r.get('timestamp') or '') > last_viewed or (r.get('is_clicked') in (0, '0', None, False))
            for r in resp_list
        )
        unseen_visible_count = sum(
            1 for r in resp_list
            if (r.get('timestamp') or '') > last_viewed or (r.get('is_clicked') in (0, '0', None, False))
        )

        return jsonify({
            'responders': resp_list,
            'has_unseen': has_unseen,
            'unseen_count': unseen_visible_count
        })
    finally:
        conn.close()

@app.route('/api/forum/responders/status', methods=['GET'])
def get_forum_responders_status():
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'has_new': False, 'count': 0})
    user_id = session['user_id']
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cur = conn.execute("SELECT setting_value FROM user_settings WHERE user_id = ? AND setting_key = 'forum_responders_last_viewed'", (user_id,))
        row = cur.fetchone()
        last_viewed = row[0] if row else '1970-01-01 00:00:00'

        cur_unseen = conn.execute('''
            SELECT COUNT(*) FROM forum_responders
            WHERE recipient_id = ? AND (timestamp > ? OR is_clicked = 0)
        ''', (user_id, last_viewed)).fetchone()
        unseen_count = cur_unseen[0] if cur_unseen else 0
        return jsonify({'has_new': (unseen_count > 0), 'count': unseen_count})
    finally:
        conn.close()

@app.route('/api/forum/responders/view', methods=['POST'])
def view_forum_responders():
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'success': False}), 403
    user_id = session['user_id']
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            INSERT INTO user_settings (user_id, setting_key, setting_value)
            VALUES (?, 'forum_responders_last_viewed', CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, setting_key) DO UPDATE SET setting_value = CURRENT_TIMESTAMP
        ''', (user_id,))
        conn.execute('''
            UPDATE forum_responders SET is_clicked = 1
            WHERE recipient_id = ?
        ''', (user_id,))
        conn.commit()
        return jsonify({'success': True})
    finally:
        conn.close()

@app.route('/api/forum/responders/click/<int:responder_id>', methods=['POST'])
def click_forum_responder(responder_id):
    if 'user_id' not in session or session.get('is_guest'):
        return jsonify({'success': False}), 403
    user_id = session['user_id']
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            UPDATE forum_responders SET is_clicked = 1
            WHERE id = ? AND recipient_id = ?
        ''', (responder_id, user_id))
        conn.commit()
        return jsonify({'success': True})
    finally:
        conn.close()

@app.route('/api/daily-score-sums', methods=['GET'])
def get_daily_score_sums():
    raw_room_id = request.args.get('room_id', '24h_4x4')
    board_dimensions = request.args.get('board_dimensions', '')
    canonical_key = normalize_24h_room_key(raw_room_id, board_dimensions)
    dims = canonical_key.replace('24h_', '')

    try:
        with get_db(row_factory=sqlite3.Row) as conn:
            # 1. Automatic backfill / recovery from historical round_history if missing
            conn.execute('''
                INSERT INTO daily_score_sums (user_id, room_id, score_sum)
                SELECT rh.user_id, ?, SUM(rh.total_score)
                FROM round_history rh
                WHERE rh.user_id > 0 
                  AND (rh.board_dimensions = ? OR rh.room_id LIKE ? OR rh.room_id = ?)
                  AND (rh.round_duration >= 7200 OR rh.room_id LIKE '%86400%' OR rh.room_id LIKE '%24h%')
                GROUP BY rh.user_id
                HAVING SUM(rh.total_score) > 0
                ON CONFLICT(user_id, room_id) DO UPDATE SET score_sum = MAX(daily_score_sums.score_sum, excluded.score_sum)
            ''', (canonical_key, dims, f"%{dims}%", canonical_key))

            # 2. Fetch all scores for this 24h room from daily_score_sums (only score_sum >= 1)
            cursor = conn.execute('''
                SELECT u.username, d.user_id, SUM(d.score_sum) as score_sum
                FROM daily_score_sums d
                JOIN users u ON d.user_id = u.id
                WHERE (d.room_id = ? OR d.room_id = ? OR d.room_id LIKE ?)
                  AND d.score_sum > 0
                GROUP BY d.user_id, u.username
                HAVING SUM(d.score_sum) > 0
                ORDER BY score_sum DESC
            ''', (canonical_key, raw_room_id, f"%{dims}%"))
            rows = cursor.fetchall()
            
            # Score Sum reflects finalized round totals summed at 12 AM boundary and is never overwritten during ongoing rounds
            players = [{'username': row['username'], 'score_sum': row['score_sum']} for row in rows if row['score_sum'] and row['score_sum'] > 0]
            return jsonify({'players': players, 'room_id': canonical_key})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/leaderboard', methods=['GET'])
def get_leaderboard_data():
    import time as _t
    # --- Params ---
    period     = request.args.get('period', 'day')
    game_type  = request.args.get('game_type', 'all')
    dims       = request.args.get('board_dimensions', 'all')
    time_limit = request.args.get('time_limit', 'all')

    # 24h rooms and Multiplayer Subanagrams do not record leaderboard information
    if game_type == 'subanagrams' or (time_limit != 'all' and str(time_limit).isdigit() and int(time_limit) >= 7200):
        return jsonify({
            'best_scores': [],
            'best_words': [],
            'best_pes': [],
            'best_pcts': [],
            'best_ratings': [],
            'avg_scores': [],
            'current_ratings': [],
            'most_games': [],
            'best_avg_pcts': [],
            'best_obscure': [],
            'best_word_counts': []
        })

    # --- TTL Cache check ---
    cache_key = f"{period}|{game_type}|{dims}|{time_limit}"
    now = _t.time()
    if cache_key in _lb_cache and now < _lb_cache_expiry.get(cache_key, 0):
        return jsonify(_lb_cache[cache_key])

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Base filters: exclude Guests, 24h rooms (>= 7200s), Multiplayer Subanagrams, and Valued Letters format rounds
        params = []
        where_clauses = [
            "u.username NOT LIKE 'Guest_%'",
            "(rh.round_duration IS NULL OR rh.round_duration < 7200)",
            "(rh.game_type IS NULL OR (rh.game_type != 'subanagrams' AND rh.game_type != '24h'))",
            "(rh.room_id IS NULL OR (rh.room_id NOT LIKE '%24h%' AND rh.room_id NOT LIKE '%86400%'))",
            "LOWER(COALESCE(rh.board_format, '')) NOT LIKE '%valued%'"
        ]

        if game_type != 'all':
            where_clauses.append("rh.game_type = ?")
            params.append(game_type)
        if dims != 'all':
            where_clauses.append("rh.board_dimensions = ?")
            params.append(dims)
        if time_limit != 'all':
            where_clauses.append("rh.round_duration = ?")
            params.append(time_limit)
        else:
            if game_type == 'all' or game_type == 'accumulative':
                where_clauses.append("(rh.game_type != 'accumulative' OR rh.round_duration != 600)")

        # Calculate Chicago local time boundaries
        chicago_tz = DAILY_TZ
        chicago_now = datetime.datetime.now(chicago_tz)
        chicago_today_str = chicago_now.strftime('%Y-%m-%d')
        chicago_week_ago_str = (chicago_now - datetime.timedelta(days=7)).strftime('%Y-%m-%d %H:%M:%S')
        chicago_month_ago_str = (chicago_now - datetime.timedelta(days=30)).strftime('%Y-%m-%d %H:%M:%S')
        chicago_year_ago_str = (chicago_now - datetime.timedelta(days=365)).strftime('%Y-%m-%d %H:%M:%S')

        period_clause = "1=1"
        if period == 'day':
            period_clause = f"date(timestamp) = '{chicago_today_str}'"
        elif period == 'week':
            period_clause = f"timestamp >= '{chicago_week_ago_str}'"
        elif period == 'month':
            period_clause = f"timestamp >= '{chicago_month_ago_str}'"
        elif period == 'year':
            period_clause = f"timestamp >= '{chicago_year_ago_str}'"

        outer_period_clause = period_clause.replace("timestamp", "rh.timestamp")
        where_clauses.append(outer_period_clause)
        base_where = " AND ".join(where_clauses)

        # Row cap: prevent unbounded full-table scans for Python-processed queries
        # Larger periods need a higher cap to ensure top-50 accuracy
        _row_cap = 500 if period == 'day' else (1000 if period == 'week' else 2000)

        # Helper to infer dimensions if missing
        def infer_lb_dims(b_dims, b_json, g_type):
            if b_dims:
                return b_dims
            if g_type == '3d':
                return '3x3x3'
            if b_json:
                try:
                    bj = json.loads(b_json) if isinstance(b_json, str) else b_json
                    if isinstance(bj, list) and len(bj) > 0:
                        if isinstance(bj[0], list):
                            if len(bj) == 3 and len(bj[0]) == 3 and isinstance(bj[0][0], list):
                                return '3x3x3'
                            return f"{len(bj)}x{len(bj[0])}"
                except:
                    pass
            return '4x4'

        # 1. Best Scores
        scores = conn.execute(f"""
            SELECT * FROM (
                SELECT rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                       rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                       rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.round_start_time,
                       ROW_NUMBER() OVER (PARTITION BY rh.user_id ORDER BY rh.total_score DESC, rh.timestamp DESC) as rn
                FROM round_history rh
                JOIN users u ON rh.user_id = u.id
                WHERE {base_where}
            ) sub WHERE rn = 1
            ORDER BY total_score DESC, timestamp DESC LIMIT 50
        """, params).fetchall()

        # 2. Best Words
        words = conn.execute(f"""
            SELECT * FROM (
                SELECT rh.best_word, rh.best_word_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                       rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                       rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.round_start_time,
                       ROW_NUMBER() OVER (PARTITION BY rh.user_id ORDER BY rh.best_word_score DESC, rh.timestamp DESC, LENGTH(rh.best_word) DESC) as rn
                FROM round_history rh
                JOIN users u ON rh.user_id = u.id
                WHERE {base_where} AND rh.best_word IS NOT NULL
            ) sub WHERE rn = 1
            ORDER BY best_word_score DESC, timestamp DESC, LENGTH(best_word) DESC LIMIT 50
        """, params).fetchall()

        # 3. Best PE
        pes = conn.execute(f"""
            SELECT * FROM (
                SELECT rh.performance_ratio, rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                       rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                       rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.total_words_avail, rh.round_start_time,
                       ROW_NUMBER() OVER (PARTITION BY rh.user_id ORDER BY rh.performance_ratio DESC, rh.timestamp DESC) as rn
                FROM round_history rh
                JOIN users u ON rh.user_id = u.id
                WHERE {base_where} AND rh.performance_ratio > 0
            ) sub WHERE rn = 1
            ORDER BY performance_ratio DESC, timestamp DESC LIMIT 50
        """, params).fetchall()

        # 4. Best Pct Found (capped to avoid full-table JSON scan)
        cursor_pcts = conn.execute(f"""
            SELECT rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                   rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                   rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.total_words_avail, rh.round_start_time
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE {base_where} AND rh.total_words_avail > 0
            ORDER BY rh.timestamp DESC
            LIMIT {_row_cap}
        """, params).fetchall()

        pcts_processed_all = []
        for r in cursor_pcts:
            d = dict(r)
            try:
                raw_words = json.loads(d.get('words_json', '[]'))
                words_list = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))]
                twa = d.get('total_words_avail', 0)
                d['pct_found'] = round(len(words_list) / twa * 100, 1) if twa > 0 else 0
            except:
                d['pct_found'] = 0
            pcts_processed_all.append(d)

        user_pcts_max = {}
        user_pcts_list = {}
        for d in pcts_processed_all:
            user = d['username']
            if user not in user_pcts_max or d['pct_found'] > user_pcts_max[user]['pct_found'] or (
                    d['pct_found'] == user_pcts_max[user]['pct_found'] and d['timestamp'] > user_pcts_max[user]['timestamp']):
                user_pcts_max[user] = d
            user_pcts_list.setdefault(user, []).append(d['pct_found'])

        for user, d in user_pcts_max.items():
            pcts = user_pcts_list.get(user, [])
            d['avg_pct'] = round(sum(pcts) / len(pcts), 1) if pcts else 0

        best_pcts = sorted(user_pcts_max.values(), key=lambda x: (x['pct_found'], x['timestamp']), reverse=True)[:50]

        # 5. Best Ratings
        ratings = conn.execute(f"""
            SELECT * FROM (
                SELECT rh.user_rating as max_rating, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                       rh.room_id, rh.timestamp, rh.game_type, rh.board_dimensions, rh.round_duration,
                       ROW_NUMBER() OVER (PARTITION BY rh.user_id ORDER BY rh.user_rating DESC, rh.timestamp DESC) as rn
                FROM round_history rh
                JOIN users u ON rh.user_id = u.id
                WHERE {base_where}
            ) sub WHERE rn = 1
            ORDER BY max_rating DESC, timestamp DESC LIMIT 50
        """, params).fetchall()

        # 6. Avg Score (Requires minimum 7 rounds)
        avgs = conn.execute(f"""
            SELECT AVG(rh.total_score) as avg_score, COUNT(*) as games, MAX(rh.timestamp) as last_active,
                   COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE {base_where}
            GROUP BY u.id
            HAVING games >= 7
            ORDER BY avg_score DESC, last_active DESC LIMIT 50
        """, params).fetchall()

        # 7. Obscure words (capped — high-scoring rounds are most likely candidates)
        cursor_obscure = conn.execute(f"""
            SELECT rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                   rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                   rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.round_start_time
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE {base_where}
            ORDER BY rh.total_score DESC
            LIMIT {_row_cap}
        """, params).fetchall()

        word_validator.ensure_csw_loaded()
        import tally_divisions as td
        use_tally = td.is_tally_divisions_enabled()
        user_obscure = {}
        for r in cursor_obscure:
            d = dict(r)
            try:
                raw_words = json.loads(d.get('words_json', '[]'))
                words_list = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))]
                if use_tally:
                    d['obscure_count'] = sum(1 for w in words_list if td.is_word_hard_by_tally(w.get('word', '')))
                else:
                    d['obscure_count'] = sum(1 for w in words_list if w.get('word', '').upper() in word_validator.unique_csw_words)
            except:
                d['obscure_count'] = 0
            user = d['username']
            if user not in user_obscure or d['obscure_count'] > user_obscure[user]['obscure_count'] or (
                    d['obscure_count'] == user_obscure[user]['obscure_count'] and d['timestamp'] > user_obscure[user]['timestamp']):
                user_obscure[user] = d

        best_obscure = sorted([x for x in user_obscure.values() if x['obscure_count'] > 0],
                              key=lambda x: (x['obscure_count'], x['timestamp']), reverse=True)[:50]

        # 7b. Highest number of words found in a single round (capped)
        cursor_word_counts = conn.execute(f"""
            SELECT rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                   rh.room_id, rh.round_number, rh.timestamp, rh.board_json, rh.words_json,
                   rh.round_duration, rh.id, rh.game_type, rh.board_dimensions, rh.round_start_time
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE {base_where} AND rh.words_json IS NOT NULL AND rh.words_json != '[]'
            ORDER BY LENGTH(rh.words_json) DESC
            LIMIT {_row_cap}
        """, params).fetchall()

        user_word_counts = {}
        for r in cursor_word_counts:
            d = dict(r)
            try:
                raw_words = json.loads(d.get('words_json', '[]'))
                words_list = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))]
                d['word_count'] = len(words_list)
            except:
                d['word_count'] = 0
            user = d['username']
            if user not in user_word_counts or d['word_count'] > user_word_counts[user]['word_count'] or (
                    d['word_count'] == user_word_counts[user]['word_count'] and d['timestamp'] > user_word_counts[user]['timestamp']):
                user_word_counts[user] = d

        best_word_counts = sorted([x for x in user_word_counts.values() if x['word_count'] > 0],
                                  key=lambda x: (x['word_count'], x['timestamp']), reverse=True)[:50]

        # 8. Avg Pct Found (capped)
        cursor_avg_pct = conn.execute(f"""
            SELECT rh.total_score, COALESCE(u.rating, 1200) as user_rating, u.username, u.country_flag, u.avatar_url,
                   rh.total_words_avail, rh.words_json, rh.timestamp
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            WHERE {base_where} AND rh.total_words_avail > 0
            ORDER BY rh.timestamp DESC
            LIMIT {_row_cap}
        """, params).fetchall()

        user_pcts = {}
        for r in cursor_avg_pct:
            d = dict(r)
            user = d['username']
            try:
                raw_words = json.loads(d.get('words_json', '[]'))
                words_list = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))]
                twa = d.get('total_words_avail', 0)
                pct = len(words_list) / twa if twa > 0 else 0
                if user not in user_pcts:
                    user_pcts[user] = {'pcts': [], 'last': d}
                user_pcts[user]['pcts'].append(pct)
            except:
                pass

        avg_pcts = []
        for user, info in user_pcts.items():
            pcts = info['pcts']
            d = info['last']
            avg_pcts.append({
                'username': user,
                'country_flag': d['country_flag'],
                'avatar_url': d['avatar_url'],
                'user_rating': d.get('user_rating', 1200),
                'avg_pct': round(sum(pcts) / len(pcts) * 100, 1),
                'games': len(pcts),
                'last_active': d.get('timestamp') or ''
            })
        best_avg_pcts = sorted(avg_pcts, key=lambda x: (x['avg_pct'], x['last_active']), reverse=True)[:50]

        # 9. Most Games Played
        if game_type != 'all':
            rating_pattern = f"{game_type}|%"
            if dims != 'all' and time_limit != 'all': rating_pattern = f"{game_type}|{dims}|{time_limit}"
            elif dims != 'all': rating_pattern = f"{game_type}|{dims}|%"
            elif time_limit != 'all': rating_pattern = f"{game_type}|%|{time_limit}"
            is_24h_filter = (time_limit != 'all' and int(time_limit) >= 7200)
            rating_subquery = "u.rating" if is_24h_filter else "COALESCE((SELECT MAX(rating) FROM user_ratings WHERE user_id = u.id AND config_key LIKE ?), 1200)"
            m_sql = f"""SELECT u.username, u.country_flag, u.avatar_url, MAX(rh.timestamp) as last_active,
                               COUNT(rh.id) as game_count, {rating_subquery} as rating,
                               COALESCE(u.rating, 1200) as user_rating,
                               rh.game_type, rh.board_dimensions, rh.round_duration
                        FROM round_history rh JOIN users u ON rh.user_id = u.id
                        WHERE {base_where} GROUP BY u.id ORDER BY game_count DESC, last_active DESC LIMIT 50"""
            m_params = [rating_pattern] + params if not is_24h_filter else params
        else:
            m_sql = f"""SELECT u.username, u.country_flag, u.avatar_url, MAX(rh.timestamp) as last_active,
                               COUNT(rh.id) as game_count,
                               (SELECT MAX(rating) FROM user_ratings
                                WHERE user_id = u.id
                                AND config_key IN (
                                    SELECT DISTINCT (game_type || '|' || board_dimensions || '|' || round_duration)
                                    FROM round_history WHERE user_id = u.id AND {period_clause}
                                )) as rating,
                               COALESCE(u.rating, 1200) as user_rating,
                               rh.game_type, rh.board_dimensions, rh.round_duration
                        FROM round_history rh JOIN users u ON rh.user_id = u.id
                        WHERE {base_where} GROUP BY u.id ORDER BY game_count DESC, last_active DESC LIMIT 50"""
            m_params = params
        most_games = conn.execute(m_sql, m_params).fetchall()

        # 10. Current Ratings (with config metadata)
        gt_pat = game_type if game_type != 'all' else '%'
        dim_pat = dims if dims != 'all' else '%'
        time_pat = time_limit if time_limit != 'all' else '%'
        cur_rating_pattern = f"{gt_pat}|{dim_pat}|{time_pat}"

        current_ratings_rows = conn.execute(f"""
            SELECT u.username, u.country_flag, u.avatar_url, MAX(rh.timestamp) as last_active,
                   COALESCE(ur_best.rating, 1200) as rating,
                   COALESCE(u.games_played, 0) as user_total_games,
                   COUNT(rh.id) as period_games,
                   EXISTS (
                       SELECT 1 FROM user_ratings ur_any
                       WHERE ur_any.user_id = u.id
                         AND ABS(ur_any.rating - 1200) >= 0.5
                   ) as rating_moved,
                   ur_best.config_key,
                   rh.game_type, rh.board_dimensions, rh.round_duration
            FROM round_history rh
            JOIN users u ON rh.user_id = u.id
            LEFT JOIN (
                SELECT user_id, rating, config_key,
                       ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY rating DESC) as rn
                FROM user_ratings
                WHERE config_key LIKE ? AND ABS(rating - 1200) >= 0.5
            ) ur_best ON ur_best.user_id = u.id AND ur_best.rn = 1
            WHERE {base_where}
            GROUP BY u.id
            ORDER BY rating DESC, last_active DESC LIMIT 1000
        """, [cur_rating_pattern] + params).fetchall()

        current_ratings = []
        for r in current_ratings_rows:
            d = dict(r)
            rating_val = d.get('rating', 1200)
            # Rule: A player rated exactly 1200 is only listed if at least one of
            # their rated configurations has moved off 1200 (i.e. they have an
            # actual rating history). Players who never left 1200 are excluded.
            if rating_val == 1200 and not d.get('rating_moved'):
                continue

            cfg_k = d.get('config_key') or ''
            parts = cfg_k.split('|')
            if len(parts) == 3:
                d['game_type'] = parts[0]
                d['board_dimensions'] = parts[1]
                try:
                    d['round_duration'] = int(parts[2])
                except:
                    d['round_duration'] = parts[2]
            else:
                d['game_type'] = d.get('game_type') or (game_type if game_type != 'all' else 'accumulative')
                d['board_dimensions'] = d.get('board_dimensions') or (dims if dims != 'all' else '4x4')
                d['round_duration'] = d.get('round_duration') or (int(time_limit) if time_limit != 'all' else 180)
            current_ratings.append(d)

        def format_result_timestamps(lst):
            formatted = []
            for item in lst:
                d = dict(item)
                if 'timestamp' in d:
                    d['timestamp'] = format_chicago_to_utc(d['timestamp'])
                if 'last_active' in d:
                    d['last_active'] = format_chicago_to_utc(d['last_active'])
                if 'board_dimensions' in d or 'board_json' in d or 'game_type' in d:
                    d['board_dimensions'] = infer_lb_dims(d.get('board_dimensions'), d.get('board_json'), d.get('game_type'))
                formatted.append(d)
            return formatted

        pes_processed = []
        for r in pes:
            d = dict(r)
            try:
                raw_words = json.loads(d.get('words_json', '[]'))
                words_list = [w for w in raw_words if not (isinstance(w, dict) and (w.get('is_penalty') or w.get('points', 0) <= 0))]
                twa = d.get('total_words_avail', 0)
                d['pct_found'] = round(len(words_list) / twa * 100, 1) if twa > 0 else 0
            except:
                d['pct_found'] = 0
            pes_processed.append(d)

        result = {
            'best_scores':    format_result_timestamps(scores),
            'best_words':     format_result_timestamps(words),
            'best_pes':       format_result_timestamps(pes_processed),
            'best_pcts':      format_result_timestamps(best_pcts),
            'best_ratings':   format_result_timestamps(ratings),
            'avg_scores':     format_result_timestamps(avgs),
            'current_ratings': format_result_timestamps(current_ratings),
            'most_games':     format_result_timestamps(most_games),
            'best_avg_pcts':  format_result_timestamps(best_avg_pcts),
            'best_obscure':   format_result_timestamps(best_obscure),
            'best_word_counts': format_result_timestamps(best_word_counts)
        }

        # Store in TTL cache
        _lb_cache[cache_key] = result
        _lb_cache_expiry[cache_key] = now + _LB_CACHE_TTL

        return jsonify(result)

    except Exception as e:
        import traceback
        print(f"Leaderboard Error: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

# --- TOURNAMENT ENDPOINTS ---

@app.route('/api/tournament/status', methods=['GET'])
def get_tournament_status():
    if 'user_id' in session:
        room_manager.update_presence(session['user_id'])
    
    # Update state before returning
    tournament_manager.update_tournament_status()
    
    t = tournament_manager.get_current_tournament()
    user_status = {'status': 'not_joined', 'has_turn': False}
    
    if t and 'user_id' in session and not session.get('is_guest'):
        user_id = session['user_id']
        with get_db(row_factory=sqlite3.Row) as conn:
            # Auto-finalize expired stale turn if user left mid-round
            if t['status'] == 'active':
                row = conn.execute('SELECT * FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                                   (t['id'], t['current_round'], user_id)).fetchone()
                if row and row['submitted_at'] is None:
                    elapsed = time.time() - row['round_start_time']
                    params = json.loads(t['parameters'])
                    time_limit = int(params.get('time_limit', 60))
                    if elapsed > time_limit + 15: # 15-second grace buffer
                        conn.execute('UPDATE tournament_scores SET submitted_at = ? WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                                     (time.time(), t['id'], t['current_round'], user_id))
                        conn.commit()
                        print(f"[Tournament] Auto-finalized expired turn for user {user_id} (elapsed: {elapsed}s)")

            p = conn.execute('SELECT * FROM tournament_participants WHERE tournament_id = ? AND user_id = ?', 
                            (t['id'], user_id)).fetchone()
            
            if p:
                user_status['status'] = p['status']
                user_status['final_rank'] = p['final_rank']
                user_status['has_turn'] = tournament_manager.has_user_turn(t['id'], user_id)
                user_status['user_id'] = user_id
                matchup = tournament_manager.get_user_matchup(t['id'], t['current_round'], user_id)
                if not matchup and p['status'] == 'eliminated':
                    for prev_r in range(t['current_round'] - 1, 0, -1):
                        matchup = tournament_manager.get_user_matchup(t['id'], prev_r, user_id)
                        if matchup:
                            break
                user_status['matchup'] = matchup

                prev_matchup = None
                if t['current_round'] > 1:
                    prev_matchup = tournament_manager.get_user_matchup(t['id'], t['current_round'] - 1, user_id)
                user_status['prev_matchup'] = prev_matchup
        
    history = tournament_manager.get_history()
    
    # Get round end time if active
    round_end_time = 0
    if t and t['status'] == 'active':
        with get_db(auto_commit=False) as conn:
            r = conn.execute('SELECT end_time FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                            (t['id'], t['current_round'])).fetchone()
            if r: round_end_time = r[0]

    round_scores = []
    if t and t['status'] == 'active':
        # Check if requesting user has completed/submitted their turn
        user_has_completed = False
        if 'user_id' in session and not session.get('is_guest'):
            user_id = session['user_id']
            with get_db(auto_commit=False) as conn:
                completed_row = conn.execute('SELECT 1 FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ? AND submitted_at IS NOT NULL',
                                             (t['id'], t['current_round'], user_id)).fetchone()
                if completed_row:
                    user_has_completed = True

        raw_scores = tournament_manager.get_round_scores(t['id'], t['current_round'])
        for rs in raw_scores:
            rs_dict = dict(rs)
            is_own = ('user_id' in session and rs_dict['user_id'] == session['user_id'])
            
            # Censor if:
            # 1. The round is still active/ongoing
            # 2. AND the requesting user has NOT completed/submitted their own turn (and it's not their own score)
            is_round_active = (time.time() < round_end_time)
            should_censor = not is_own and is_round_active and not user_has_completed
            
            if should_censor:
                rs_dict['submitted_words'] = []
                rs_dict['board_data'] = None
            else:
                if rs_dict.get('submitted_words'):
                    rs_dict['submitted_words'] = json.loads(rs_dict['submitted_words'])
            round_scores.append(rs_dict)

    with get_db(auto_commit=False) as conn:
        total_participants = conn.execute('SELECT COUNT(*) FROM tournament_participants WHERE tournament_id = ?', (t['id'],)).fetchone()[0]
        
        params = json.loads(t['parameters'])
        if t['status'] == 'active':
            # Fetch current round uniqueness for the spinner set display
            r_data = conn.execute('SELECT board_data FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                                 (t['id'], t['current_round'])).fetchone()
            if r_data:
                try:
                    board_meta = json.loads(r_data[0])
                    actual_ratio = board_meta.get('uniqueness_ratio', 0.0)
                    params['uniqueness_ratio'] = actual_ratio
                    if board_meta.get('difficulty'):
                        params['difficulty'] = board_meta.get('difficulty')
                except:
                    params['uniqueness_ratio'] = 0.0

    from tournament_logic import GRACE_PERIOD as _GRACE_PERIOD
    grace_end_time = (t['completed_at'] + _GRACE_PERIOD) if t.get('completed_at') else 0

    return jsonify({
        'status': t['status'],
        'id': t['id'],
        'start_date': t['start_date'],
        'parameters': params,
        'current_round': t['current_round'],
        'completed_at': t['completed_at'],
        'grace_end_time': grace_end_time,
        'round_end_time': round_end_time,
        'user_status': user_status,
        'history': history,
        'round_scores': round_scores,
        'standings': tournament_manager.get_tournament_standings(t['id']),
        'all_matchups': tournament_manager.get_all_matchups(t['id'], t['current_round']) if t['status'] in ('active', 'completed') else [],
        'all_tournament_matchups': tournament_manager.get_all_tournament_matchups(t['id']) if t['status'] in ('active', 'completed') else [],
        'total_participants': total_participants,
        'is_guest': session.get('is_guest', False)
    })

@app.route('/api/tournament/join', methods=['POST'])
@login_required
def join_tournament():
    if session.get('is_guest'):
        return jsonify({'error': 'Guests cannot participate in tournaments'}), 403
        
    t = tournament_manager.get_current_tournament()
    if t['status'] != 'signup':
        return jsonify({'error': 'Signup period is over'}), 400
        
    user_id = session['user_id']
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            INSERT OR IGNORE INTO tournament_participants (tournament_id, user_id, joined_at)
            VALUES (?, ?, ?)
        ''', (t['id'], user_id, time.time()))
        conn.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/tournament/forfeit', methods=['POST'])
@login_required
def forfeit_tournament():
    if session.get('is_guest'):
        return jsonify({'error': 'Guest access denied'}), 403
        
    t = tournament_manager.get_current_tournament()
    user_id = session['user_id']
    
    success = tournament_manager.forfeit_turn(t['id'], t['current_round'], user_id)
    return jsonify({'success': success})

@app.route('/tournament/game')
@login_required
def tournament_game_page():
    if session.get('is_guest'):
        return redirect('/')
    return render_template('index.html') # The frontend will handle the specific layout via JS

@app.route('/api/tournament/game-state', methods=['GET'])
@login_required
def get_tournament_game_state():
    if session.get('is_guest'):
        return jsonify({'error': 'Guest access denied'}), 403
        
    t = tournament_manager.get_current_tournament()
    if t['status'] != 'active':
        return jsonify({'error': 'No active tournament'}), 400
        
    user_id = session['user_id']
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Check active participant status
        p = conn.execute('SELECT status FROM tournament_participants WHERE tournament_id = ? AND user_id = ?', 
                         (t['id'], user_id)).fetchone()
        if not p or p['status'] != 'active':
            return jsonify({'error': 'Not an active participant'}), 403
            
        # Check if already started or finished this round
        existing = conn.execute('SELECT * FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                                (t['id'], t['current_round'], user_id)).fetchone()
                                
        if existing:
            if existing['submitted_at'] is not None:
                return jsonify({'error': 'Not your turn or already played'}), 403
            else:
                # User started previously but left mid-round and is returning. End turn!
                conn.execute('UPDATE tournament_scores SET submitted_at = ? WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                             (time.time(), t['id'], t['current_round'], user_id))
                conn.commit()
                return jsonify({'error': 'Turn ended because you left mid-round'}), 403
                
        # First time starting. Initialize row.
        now = time.time()
        conn.execute('''
            INSERT INTO tournament_scores (tournament_id, round_number, user_id, score, submitted_words, submitted_at, round_start_time)
            VALUES (?, ?, ?, 0, '[]', NULL, ?)
        ''', (t['id'], t['current_round'], user_id, now))
        conn.commit()
        
        r = conn.execute('SELECT * FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                        (t['id'], t['current_round'])).fetchone()
    finally:
        conn.close()
    
    if not r:
        return jsonify({'error': 'Round data not found'}), 404
        
    params = json.loads(t['parameters'])
    board_raw = json.loads(r['board_data'])
    
    # Support new dict format OR legacy list format
    if isinstance(board_raw, dict):
        board = board_raw.get('board')
        bonus_word = board_raw.get('bonus_word', '')
        all_words = board_raw.get('all_words', [])
        if 'word_count_range' in board_raw:
            params['word_count_range'] = board_raw['word_count_range']
        elif all_words:
            params['word_count_range'] = SpinnerSet.get_factchecked_wc_range(len(all_words), use_added_words=params.get('use_added_words', False), dictionary=params.get('dictionary', 'NWL'))
        if 'min_word_length' in board_raw:
            params['min_word_length'] = board_raw['min_word_length']
        if all_words:
            min_l_t = int(params.get('min_word_length', 3) or 3)
            all_words = [w for w in all_words if len(w) >= min_l_t]
            if all_words:
                actual_min = min(len(w) for w in all_words)
                if actual_min != min_l_t:
                    params['min_word_length'] = actual_min
    else:
        board = board_raw
        bonus_word = ''
        all_words = []

    word_validator.ensure_csw_loaded()
    t_csw_only = [w for w in (all_words or []) if word_validator.is_csw_only(w)]
    t_added = [w for w in (all_words or []) if word_validator.is_added_word(w)]
    t_counts_by_len = {
        '_round': t['current_round'],
        '_total': len(all_words or []),
        '_min_len': params.get('min_word_length', 3),
        **{str(l): sum(1 for w in (all_words or []) if len(w) == l) for l in range(1, 31)}
    }
    
    t_fmt = board_raw.get('board_format', 'Normal') if isinstance(board_raw, dict) else params.get('board_format', 'Normal')
    t_bonus_cell = board_raw.get('bonus_cell') if isinstance(board_raw, dict) else None
    t_word_points = {
        str(w).upper(): calculate_word_score(
            word=w,
            bonus_word=bonus_word,
            board_format=t_fmt,
            bonus_cell=t_bonus_cell,
            board=board
        )
        for w in (all_words or [])
    }

    return jsonify({
        'tournament_id': t['id'],
        'round_number': t['current_round'],
        'board': board,
        'bonus_word': bonus_word,
        'bonus_cell': t_bonus_cell,
        'board_format': t_fmt,
        'all_words': all_words,
        'word_points': t_word_points,
        'csw_only_words': t_csw_only,
        'added_words': t_added,
        'total_counts_by_len': t_counts_by_len,
        'params': params,
        'end_time': r['end_time'],
        'server_time': time.time()
    })

@app.route('/api/tournament/winner-turn/<int:tid>/<username>', methods=['GET'])
@login_required
def get_tournament_winner_turn(tid, username):
    if session.get('is_guest'):
        return jsonify({'error': 'Guest access denied'}), 403
    data = tournament_manager.get_winner_turn_data(tid, username)
    if not data:
        return jsonify({'error': 'Winner turn data not found'}), 404
    return jsonify(data)

@app.route('/api/tournament/submit', methods=['POST'])
@login_required
def submit_tournament_score():
    if session.get('is_guest'):
        return jsonify({'error': 'Guest access denied'}), 403
        
    data = request.json
    tid = data.get('tournament_id')
    round_num = data.get('round_number')
    words_data = data.get('words', []) # Now objects with 'word', 'points', 'timestamp'
    round_start_time = data.get('round_start_time', time.time())
    
    user_id = session['user_id']
    
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    p = conn.execute('SELECT status FROM tournament_participants WHERE tournament_id = ? AND user_id = ?', (tid, user_id)).fetchone()
    if not p or p['status'] != 'active':
        conn.close()
        return jsonify({'error': 'Not an active participant'}), 403
        
    existing = conn.execute('SELECT submitted_at FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                            (tid, round_num, user_id)).fetchone()
    conn.close()
    
    if not existing:
        return jsonify({'error': 'Turn not started yet'}), 403
        
    if existing['submitted_at'] is not None:
        return jsonify({'error': 'Turn already completed/submitted'}), 403
        
    # FETCH ROUND DATA for validation
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    t = conn.execute('SELECT * FROM tournaments WHERE id = ?', (tid,)).fetchone()
    r = conn.execute('SELECT * FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                    (tid, round_num)).fetchone()
    conn.close()
    
    if not t or not r:
        return jsonify({'error': 'Tournament or round not found'}), 404
        
    params = json.loads(t['parameters'])
    board_raw = json.loads(r['board_data'])
    
    # NEW: Handle dict format with real bonus_word
    if isinstance(board_raw, dict):
        board = board_raw.get('board')
        target_bonus_word = board_raw.get('bonus_word', '').upper()
        # Fallback to length-only if word is missing but length is provided
        bonus_len_target = params.get('bonus_word_length', 0)
    else:
        board = board_raw
        target_bonus_word = None # Legacy tournaments don't have a specific word
        bonus_len_target = params.get('bonus_word_length', 0)

    dict_name = params.get('dictionary', 'NWL')
    min_len = (board_raw.get('min_word_length') if isinstance(board_raw, dict) and board_raw.get('min_word_length') else params.get('min_word_length', 3))
    use_aw = params.get('use_added_words', False)
    
    # LOAD DICTIONARY
    official_dict = word_validator.load_dictionary(dict_name, use_added_words=use_aw)
    
    # VALIDATE WORDS & CALCULATE SCORE
    valid_words = []
    total_score = 0
    
    for item in words_data:
        word = item.get('word', '').strip().upper()
        if not word: continue
        if len(word) < min_len: continue
        if word not in official_dict: continue
        
        # Verify on board
        if not word_validator.find_word_on_board(board, word): continue
        
        # Check uniqueness in valid_words to avoid double scoring
        if not any(v['word'] == word for v in valid_words):
            is_bonus = (target_bonus_word and word == target_bonus_word.upper())
            fmt = params.get('board_format', 'Normal')
            bonus_cell = board_raw.get('bonus_cell') if isinstance(board_raw, dict) else None
            
            # Authoritative scoring calculation from scoring.py
            pts = calculate_word_score(
                word=word,
                bonus_word=target_bonus_word,
                board_format=fmt,
                bonus_cell=bonus_cell,
                board=board
            )
            
            valid_words.append({
                'word': word,
                'points': pts,
                'timestamp': item.get('timestamp', time.time()),
                'is_bonus': is_bonus
            })
            total_score += pts
            
    total_score = max(0, total_score)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            UPDATE tournament_scores 
            SET score = ?, submitted_words = ?, submitted_at = ?, round_start_time = ?
            WHERE tournament_id = ? AND round_number = ? AND user_id = ?
        ''', (total_score, json.dumps(valid_words), time.time(), round_start_time, tid, round_num, user_id))
        conn.commit()
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

    try:
        tournament_manager.update_matchup_winners(tid, round_num)
        tournament_manager.update_tournament_status()
    except Exception as e:
        print(f"[Tournament] Exception evaluating matchup winner: {e}")

    return jsonify({'success': True, 'score': total_score})


@app.route('/api/tournament/save-draft', methods=['POST'])
@login_required
def save_tournament_draft():
    if session.get('is_guest'):
        return jsonify({'error': 'Guest access denied'}), 403
        
    data = request.json
    tid = data.get('tournament_id')
    round_num = data.get('round_number')
    words_data = data.get('words', []) # Now objects with 'word', 'points', 'timestamp'
    round_start_time = data.get('round_start_time', time.time())
    
    user_id = session['user_id']
    
    # FETCH ROUND DATA for validation
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    t = conn.execute('SELECT * FROM tournaments WHERE id = ?', (tid,)).fetchone()
    r = conn.execute('SELECT * FROM tournament_rounds WHERE tournament_id = ? AND round_number = ?',
                    (tid, round_num)).fetchone()
    if not t or not r:
        conn.close()
        return jsonify({'error': 'Tournament or round not found'}), 404
        
    # Check participant and draft validity
    p = conn.execute('SELECT status FROM tournament_participants WHERE tournament_id = ? AND user_id = ?', (tid, user_id)).fetchone()
    if not p or p['status'] != 'active':
        conn.close()
        return jsonify({'error': 'Not an active participant'}), 403
        
    existing = conn.execute('SELECT submitted_at FROM tournament_scores WHERE tournament_id = ? AND round_number = ? AND user_id = ?',
                            (tid, round_num, user_id)).fetchone()
    conn.close()
    
    if not existing:
        return jsonify({'error': 'Turn not started yet'}), 403
        
    if existing['submitted_at'] is not None:
        return jsonify({'error': 'Turn already completed/submitted'}), 403
        
    params = json.loads(t['parameters'])
    board_raw = json.loads(r['board_data'])
    
    if isinstance(board_raw, dict):
        board = board_raw.get('board')
        target_bonus_word = board_raw.get('bonus_word', '').upper()
        bonus_len_target = params.get('bonus_word_length', 0)
    else:
        board = board_raw
        target_bonus_word = None
        bonus_len_target = params.get('bonus_word_length', 0)

    dict_name = params.get('dictionary', 'NWL')
    min_len = params.get('min_word_length', 3)
    use_aw = params.get('use_added_words', False)
    
    official_dict = word_validator.load_dictionary(dict_name, use_added_words=use_aw)
    
    valid_words = []
    total_score = 0
    
    for item in words_data:
        word = item.get('word', '').strip().upper()
        if not word: continue
        if len(word) < min_len: continue
        if word not in official_dict: continue
        if not word_validator.find_word_on_board(board, word): continue
        
        if not any(v['word'] == word for v in valid_words):
            is_bonus = (target_bonus_word and word == target_bonus_word.upper())
            fmt = params.get('board_format', 'Normal')
            bonus_cell = board_raw.get('bonus_cell') if isinstance(board_raw, dict) else None
            
            # Authoritative scoring calculation from scoring.py
            pts = calculate_word_score(
                word=word,
                bonus_word=target_bonus_word,
                board_format=fmt,
                bonus_cell=bonus_cell,
                board=board
            )
            
            valid_words.append({
                'word': word,
                'points': pts,
                'timestamp': item.get('timestamp', time.time()),
                'is_bonus': is_bonus
            })
            total_score += pts
            
    total_score = max(0, total_score)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        conn.execute('''
            UPDATE tournament_scores 
            SET score = ?, submitted_words = ?, round_start_time = ?
            WHERE tournament_id = ? AND round_number = ? AND user_id = ?
        ''', (total_score, json.dumps(valid_words), round_start_time, tid, round_num, user_id))
        conn.commit()
        return jsonify({'success': True, 'score': total_score})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()



def check_board_config_feasibility(parameters):
    if not isinstance(parameters, dict):
        return True, ""
    
    dims = str(parameters.get('board_dimensions') or '4x4').lower().replace(' ', '')
    min_len_raw = parameters.get('min_word_length')
    range_str = str(parameters.get('word_count_range') or '').strip()
    dict_str = str(parameters.get('dictionary') or '').upper()
    is_aw = ('+ AW' in dict_str) or ('+AW' in dict_str) or (dict_str in ['AW', 'ADDED_WORDS'])

    if min_len_raw is None or str(min_len_raw).lower() in ['random', 'none', 'null', 'nan']:
        return True, ""
    if not range_str or range_str.lower() in ['random', 'none', 'null', 'nan']:
        return True, ""

    try:
        min_len = int(min_len_raw)
    except (ValueError, TypeError):
        return True, ""

    is_unfeasible = False
    if dims in ['6x8', '3x3x3']:
        if min_len >= 8 and range_str in ['400-500', '500+']:
            is_unfeasible = True
        elif min_len >= 7 and range_str == '500+' and not is_aw:
            is_unfeasible = True
    elif dims == '5x7':
        if min_len >= 7 and range_str in ['400-500', '500+']:
            is_unfeasible = True
        elif min_len >= 6 and range_str == '500+' and not is_aw:
            is_unfeasible = True
    elif dims == '4x6':
        if min_len >= 6 and range_str in ['400-500', '500+']:
            is_unfeasible = True
        elif min_len >= 5 and range_str == '500+' and not is_aw:
            is_unfeasible = True
        elif min_len >= 4 and range_str == '500+' and not is_aw:
            is_unfeasible = True
    elif dims == '4x4':
        if min_len >= 5 and range_str in ['400-500', '500+']:
            is_unfeasible = True
        elif min_len >= 4 and range_str in ['400-500', '500+'] and not is_aw:
            is_unfeasible = True
        elif range_str == '500+' and not is_aw:
            is_unfeasible = True

    if is_unfeasible:
        msg = f"Unable to find a board matching these parameters (<strong>{dims.upper()}</strong>, <strong>{min_len}-letter minimum</strong>, and <strong>{range_str} words</strong>).<br><br>Please modify the board configurations to more-commonly found parameters and try again."
        return False, msg

    return True, ""

@app.route('/api/solo-match/create', methods=['POST'])
def create_solo_match():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
        
    data = request.json or {}
    parameters = data.get('parameters', {})
    participants = data.get('participants', [])

    feasible, msg = check_board_config_feasibility(parameters)
    if not feasible:
        return jsonify({
            'success': False,
            'title': 'Configuration Notice',
            'error': msg,
            'message': msg
        }), 400
    
    print(f"[app.py] Creating Solo Match for {session.get('username')} (ID: {session.get('user_id')})")
    print(f"[app.py] Params: {parameters}")
    print(f"[app.py] Bots: {participants}")
    
    # 1. Create a GameRoom for Solo Practice
    def _safe_int_param(val, default_val):
        if val is None or str(val).lower() in ['random', 'none', 'null', 'nan']:
            return default_val
        try:
            return int(val)
        except Exception:
            return default_val

    # 1. Create a GameRoom for Solo Practice
    # Force a unique ID and mark as private to skip singleton logic
    room_id = f"practice_{session['username']}_{int(time.time())}"
    game_type = 'solo_accumulative' # Isolated mode for solo play
    time_limit = _safe_int_param(parameters.get('time_limit'), 60)
    board_dimensions = parameters.get('board_dimensions', '4x4')
    is_24h_room = (time_limit >= 7200)
    if is_24h_room:
        floor_len = 3
        if '4x6' in str(board_dimensions): floor_len = 4
        elif '5x7' in str(board_dimensions): floor_len = 5
        elif '6x8' in str(board_dimensions) or '3x3x3' in str(board_dimensions): floor_len = 6
        parameters['min_word_length'] = floor_len
        parameters['word_count_range'] = '300-400'
        parameters['board_format'] = 'Valued Letters'
        parameters['use_added_words'] = False
        clean_d = str(parameters.get('dictionary', 'NWL')).replace('+ AW', '').replace('+AW', '').strip()
        parameters['dictionary'] = 'CSW' if 'CSW' in clean_d.upper() else 'NWL'
    
    room = room_manager.create_room(
        room_id, game_type, time_limit, board_dimensions, is_private=True,
        is_solo=True, initial_solo_params=dict(parameters)
    )
    room.is_solo = True # Disables history and statistics
    room.initial_solo_params = dict(parameters)
    
    # 2. Configure Parameters (Randomize by default if not strictly specified)
    dict_name = parameters.get('dictionary')
    if not dict_name or dict_name == 'random':
        from spinner_set import SpinnerSet
        dict_name = SpinnerSet._spin_dictionary()
        
    # Extract + AW from dictionary name
    is_24h_room = (time_limit >= 7200)
    use_aw_flag = False
    if dict_name and ('+ AW' in str(dict_name) or '+AW' in str(dict_name)):
        use_aw_flag = not is_24h_room
        dict_name = str(dict_name).replace('+ AW', '').replace('+AW', '').strip()
    elif dict_name == 'AW':
        use_aw_flag = not is_24h_room
        dict_name = 'NWL'
    
    if is_24h_room:
        use_aw_flag = False
        if not dict_name or dict_name not in ['NWL', 'CSW']:
            dict_name = 'NWL'

    from spinner_set import SpinnerSet
    board_format = 'Valued Letters' if is_24h_room else parameters.get('board_format')
    if not is_24h_room and (not board_format or board_format == 'random'):
        board_format = SpinnerSet._spin_board_format(is_24h=False, dimensions=board_dimensions)
    elif not board_format:
        board_format = 'Normal'
    if not is_24h_room:
        board_format = SpinnerSet.resolve_specific_format(board_format, None)

    # First-round difficulty randomization
    target_difficulty = parameters.get('difficulty', 'random')
    if target_difficulty == 'random' or not target_difficulty:
        target_difficulty = SpinnerSet._spin_difficulty(board_dimensions)

    # Min word length: spin according to board dimension weights if not specified or 'random'
    min_word_len_raw = parameters.get('min_word_length')
    if not min_word_len_raw or min_word_len_raw == 'random':
        min_word_len = SpinnerSet._spin_min_word_length(board_dimensions)
    else:
        min_word_len = _safe_int_param(min_word_len_raw, SpinnerSet.get_allowed_min_lengths(board_dimensions)[0])

    # Point range / word count: allow user to specify, else spin a default
    custom_word_count_range = parameters.get('word_count_range', 'random')
    if is_24h_room:
        wc_range = '300-400'
    elif custom_word_count_range == 'random' or not custom_word_count_range:
        wc_range = SpinnerSet._spin_word_count(dict_name, min_word_len, target_difficulty, board_dimensions, use_added_words=use_aw_flag)
    else:
        # Use custom range provided by user
        wc_range = custom_word_count_range

    if use_aw_flag and wc_range in ['50-100', '100-200', '200-300']:
        wc_range = '300-400'

    # Bonus word length: spin if random (equal weights for 6-10)
    bonus_len_choice = parameters.get('bonus_word_length', 'random')
    if bonus_len_choice == 'random' or not bonus_len_choice or str(bonus_len_choice) in ['0', 'None', 'null', 'nan']:
        import random
        bonus_word_len = random.choices([6, 7, 8, 9, 10], weights=[20, 20, 20, 20, 20])[0]
    else:
        bonus_word_len = _safe_int_param(bonus_len_choice, 8)
    bonus_word_len = max(min_word_len, bonus_word_len)

    # Check if the user wants randomization per round
    room.randomize_spinner = (
        parameters.get('dictionary') == 'random' or
        parameters.get('difficulty', 'random') == 'random' or
        parameters.get('word_count_range', 'random') == 'random' or
        parameters.get('board_format', 'random') == 'random' or
        parameters.get('bonus_word_length', 'random') == 'random'
    )

    initial_bw_len = bonus_word_len
    if getattr(room, 'bonus_word', None):
        initial_bw_len = len(room.bonus_word)
    elif getattr(room, 'next_round_bonus', None):
        initial_bw_len = len(room.next_round_bonus)

    # Check if create_room already kickstarted Round 1 with an authentic board
    has_kickstarted_board = False
    if getattr(room, 'board', None) and getattr(room, 'all_words', None) and getattr(room, 'state', '') == 'active':
        try:
            b_grid = room.board
            if isinstance(b_grid[0], list) and b_grid[0] and isinstance(b_grid[0][0], list):
                has_kickstarted_board = any(any(str(c).strip() for c in r) for f in b_grid for r in f)
            else:
                has_kickstarted_board = any(any(str(c).strip() for c in r) for r in b_grid)
        except Exception:
            has_kickstarted_board = False

    if not has_kickstarted_board:
        dict_display = f"{dict_name} + AW" if use_aw_flag else dict_name
        room.spinner_params = {
            'dictionary': dict_display,
            'min_word_length': min_word_len,
            'bonus_word_length': initial_bw_len,
            'board_format': board_format,
            'difficulty': target_difficulty,
            'word_count_range': wc_range,
            'use_added_words': use_aw_flag
        }
        room.spinner_params = SpinnerSet.sanitize_params(room.spinner_params, board_dimensions, is_24h_room)
        if parameters.get('difficulty') and str(parameters.get('difficulty')).lower() != 'random':
            room.spinner_params['difficulty'] = SpinnerSet.strip_difficulty_pct(parameters.get('difficulty'))
        room.use_added_words = use_aw_flag
    
    # Cleanup only if NOT in this room
    cleanup_user_rooms(session['user_id'], exclude_room_id=room_id)
    
    # Add Player
    rating = 1200
    if not session.get('is_guest'):
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30)
            # Use mode-specific rating for initial entry to avoid global rating bleed
            display_game_type = game_type.replace('solo_', '')
            config_key = f"{display_game_type}|{board_dimensions}|{time_limit}"
            # 24-hour rooms exception: load global rating from users table
            is_24h = (time_limit >= 7200)
            if is_24h:
                cur = conn.execute('SELECT rating FROM users WHERE id = ?', (session['user_id'],))
                row = cur.fetchone()
                if row:
                    rating = row[0]
                else:
                    rating = 1200
            else:
                cur = conn.execute('SELECT rating FROM user_ratings WHERE user_id = ? AND config_key = ?', 
                                 (session['user_id'], config_key))
                row = cur.fetchone()
                if row: 
                    rating = row[0]
                else:
                     # Every room starts the user at 1200, completely unique to this room configuration
                     rating = 1200
            conn.close()
        except Exception as e:
            print(f"[app.py] DB Error fetching rating for solo: {e}")
            pass
        
    room.add_player(session['user_id'], session['username'], rating, is_guest=session.get('is_guest', False))
    print(f"[app.py] Added human player {session.get('username')} to room {room_id}")
    
    # Add Bots
    import random
    for bot in participants:
        if bot.get('is_ai'):
            ai_id = -random.randint(10000, 999999)
            room.add_player(ai_id, bot['username'], bot.get('ai_rating', 1200))
            p = room.get_player(ai_id)
            if p:
                p.is_ai = True
                p.ai_rating = bot.get('ai_rating', 1200)
                print(f"[app.py] Added AI bot {bot['username']} to room {room_id}")

    # USER DIRECTIVE: Dispatch board generation to background thread and return room_id INSTANTLY (0ms delay)
    # The user enters the room immediately, and the board loads smoothly inside the room view!
    import threading
    if has_kickstarted_board:
        print(f"[app.py] Solo room {room_id} already kickstarted with board in create_room; pre-generating next round.")
        threading.Thread(target=room_manager.pre_generate_next_round, args=(room_id,), daemon=True).start()
    else:
        print(f"[app.py] Dispatching round start to background thread for instant solo room entry: {room_id}")
        room.state = 'loading'
        room.starting_round = True
        room._round_start_init_time = time.time()
        threading.Thread(target=room_manager.start_round, args=(room_id,), daemon=True).start()
    
    state = None
    try:
        state, _ = get_room_state_dict(room_id, uid=session.get('user_id'))
    except Exception as se:
        print(f"[create_solo_match] warning getting state: {se}")

    print(f"[app.py] Solo match creation complete. Returning success to client instantly.")
    return jsonify({'success': True, 'room_id': room_id, 'state': state})

# --- PRIVATE MATCHES ---

@app.route('/api/private-match/create', methods=['POST'])
@login_required
def create_private_match():
    if session.get('is_guest'):
        return jsonify({'error': 'Guests cannot use this feature'}), 403
        
    data = request.json or {}
    match_type = data.get('match_type')
    parameters = data.get('parameters', {})
    
    feasible, msg = check_board_config_feasibility(parameters)
    if not feasible:
        return jsonify({
            'success': False,
            'title': 'Configuration Notice',
            'error': msg,
            'message': msg
        }), 400
        
    participants = data.get('participants', [])
    if match_type == 'with_friends' and any(isinstance(p, dict) and p.get('is_ai') for p in participants):
        return jsonify({
            'success': False,
            'error': 'AI bots are only allowed in Solo matches.',
            'message': 'AI bots are only allowed in Solo matches.'
        }), 400
    
    try:
        match_id = private_match_manager.create_match(session['user_id'], match_type, parameters, participants)
        return jsonify({'success': True, 'match_id': match_id})
    except ValueError as e:
        return jsonify({'error': str(e), 'message': str(e)}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        error_msg = f"Failed to create match: {str(e)}"
        print(f"DEBUG: Create Match Error Local State - match_type={match_type}, parameters={parameters}")
        return jsonify({'error': error_msg}), 500

@app.route('/api/private-match/list', methods=['GET'])
@login_required
def list_private_matches():
    if session.get('is_guest'):
        return jsonify({'your_turn': [], 'their_turn': [], 'history': []})
        
    matches = private_match_manager.get_matches_for_user(session['user_id'], session['username'])
    return jsonify(matches)

@app.route('/api/private-match/invites', methods=['GET'])
@login_required
def list_private_match_invites():
    if session.get('is_guest'):
        return jsonify([])
    
    invites = private_match_manager.get_invites_for_user(session['username'])
    return jsonify(invites)

@app.route('/api/private-match/status/<int:match_id>', methods=['GET'])
@login_required
def get_private_match_status(match_id):
    # Get current round info, board, etc.
    conn = private_match_manager.get_db()
    conn.row_factory = sqlite3.Row
    m = conn.execute('SELECT * FROM private_matches WHERE id = ?', (match_id,)).fetchone()
    if not m:
        conn.close()
        return jsonify({'error': 'Match not found'}), 404
        
    round_num = m['current_round']
    if round_num == 0:
        conn.close()
        return jsonify({'error': 'Match is still being initialized. Please wait.'}), 202

    r = conn.execute('SELECT * FROM private_match_rounds WHERE match_id = ? AND round_number = ?', (match_id, round_num)).fetchone()
    
    # Check if user is participant
    p = conn.execute('SELECT 1 FROM private_match_players WHERE match_id = ? AND user_id = ?', (match_id, session['user_id'])).fetchone()
    if not p:
        conn.close()
        return jsonify({'error': 'Not a participant'}), 403
        
    # Check if user has already played their turn for this round
    turn = conn.execute('SELECT 1 FROM private_match_turns WHERE match_id = ? AND round_number = ? AND user_id = ?',
                        (match_id, round_num, session['user_id'])).fetchone()
    if turn:
        conn.close()
        return jsonify({'error': 'You have already played your turn for this round.'}), 400
        
    if not r:
        conn.close()
        return jsonify({'error': f'Round {round_num} board data not found. It may still be generating.'}), 202

    conn.close()
    
    # Merge round-specific parameters if available
    params = json.loads(m['parameters'])
    if r['word_count_range']:
        try:
            params['word_count_range'] = json.loads(r['word_count_range'])
        except:
            params['word_count_range'] = r['word_count_range']
    if r['all_words']:
        try:
            aw_dict = json.loads(r['all_words'])
            if aw_dict:
                actual_min = min(len(w) for w in aw_dict.keys())
                if actual_min > params.get('min_word_length', 3):
                    params['min_word_length'] = actual_min
                params['word_count_range'] = SpinnerSet.get_factchecked_wc_range(len(aw_dict), use_added_words=params.get('use_added_words', False), dictionary=params.get('dictionary', 'NWL'))
        except:
            pass
    if r['board_format']:
        params['board_format'] = r['board_format']
    try:
        if r['dictionary']:
            params['dictionary'] = r['dictionary']
    except:
        pass
    try:
        if r['difficulty']:
            params['difficulty'] = r['difficulty']
    except:
        pass
    try:
        if r['bonus_word']:
            params['bonus_word_length'] = len(r['bonus_word'])
        else:
            params['bonus_word_length'] = 'None'
    except:
        pass

    # NEW: Record/Retrieve the persistent turn start time for this user
    # This prevents them from resetting the timer by leaving and re-entering the match.
    start_time = private_match_manager.record_start_time(match_id, round_num, session['user_id'])
    time_limit = params.get('time_limit', 60)
    calculated_end_time = start_time + time_limit
    now = time.time()
    time_remaining = max(0, calculated_end_time - now)

    pm_all_words = json.loads(r['all_words']) if r['all_words'] else []
    pm_word_list = list(pm_all_words.keys()) if isinstance(pm_all_words, dict) else list(pm_all_words or [])
    word_validator.ensure_csw_loaded()
    pm_csw_only = [w for w in pm_word_list if word_validator.is_csw_only(w)]
    pm_added = [w for w in pm_word_list if word_validator.is_added_word(w)]
    pm_counts_by_len = {
        '_round': round_num,
        '_total': len(pm_word_list),
        '_min_len': params.get('min_word_length', 3),
        **{str(l): sum(1 for w in pm_word_list if len(w) == l) for l in range(1, 31)}
    }

    return jsonify({
        'match_id': match_id,
        'current_round': round_num,
        'parameters': params,
        'board': json.loads(r['board_data']),
        'bonus_word': r['bonus_word'],
        'bonus_cell': json.loads(r['bonus_cell']) if r['bonus_cell'] else None,
        'all_words': pm_all_words,
        'csw_only_words': pm_csw_only,
        'added_words': pm_added,
        'total_counts_by_len': pm_counts_by_len,
        'end_time': calculated_end_time,
        'time_remaining': time_remaining
    })

@app.route('/api/private-match/submit', methods=['POST'])
@login_required
def submit_private_match_turn():
    try:
        data = request.json
        match_id = data.get('match_id')
        round_number = data.get('round_number')
        words_data = data.get('words', [])
        
        # RECALCULATE SCORE on the server for safety and consistency with scoring.py
        conn = private_match_manager.get_db()
        m = conn.execute('SELECT parameters FROM private_matches WHERE id = ?', (match_id,)).fetchone()
        r = conn.execute('SELECT board_data, bonus_word, bonus_cell, dictionary FROM private_match_rounds WHERE match_id = ? AND round_number = ?', (match_id, round_number)).fetchone()
        conn.close()
        
        if not m or not r:
            return jsonify({'error': 'Match or round data not found'}), 404
            
        params = json.loads(m['parameters'])
        board = json.loads(r['board_data'])
        bonus_word = r['bonus_word']
        bonus_cell_raw = r['bonus_cell']
        bonus_cell = json.loads(bonus_cell_raw) if bonus_cell_raw else None
        fmt = params.get('board_format', 'Normal')
        
        valid_words = []
        total_score = 0
        
        # Dictionary for validation
        dict_name = params.get('dictionary', 'NWL')
        try:
            if 'dictionary' in r.keys() and r['dictionary']:
                dict_name = r['dictionary']
        except:
            pass
        use_aw = params.get('use_added_words', True)
        official_dict = word_validator.load_dictionary(dict_name, use_added_words=use_aw)
        
        for item in words_data:
            word = item.get('word', '').strip().upper()
            path = item.get('path', None)
            if not word or word in [v['word'] for v in valid_words]:
                continue
            
            # Basic validation
            if len(word) < params.get('min_word_length', 3):
                continue
            
            # MANDATORY: Always verify the word is actually on the board using server-side logic
            is_on_board = word_validator.find_word_on_board(board, word)
                
            pts = 0
            is_bonus = False
            details = None
            if word in official_dict and is_on_board:
                res = calculate_word_score(word, bonus_word=bonus_word, board_format=fmt, board=board, path=path, bonus_cell=bonus_cell, is_private=True, return_details=True, strict_path=True)
                pts = res['total']
                details = res
                is_bonus = (bonus_word and word == bonus_word.upper())
            elif 'penalty' in fmt.lower() and is_on_board:
                pts = -3 # Penalty for words on board but not in dict
                details = {'total': -3, 'base': -3, 'bonus_word_points': 0, 'bonus_letter_points': 0}
                
            if pts == 0 and not (is_on_board and 'penalty' in fmt.lower()):
                continue # Skip invalid words that aren't penalties

            valid_words.append({
                'word': word,
                'points': pts,
                'is_bonus': is_bonus,
                'score_details': details,
                'timestamp': item.get('timestamp', time.time())
            })
            total_score += pts
            if total_score < 0:
                total_score = 0
        
        private_match_manager.submit_turn(match_id, round_number, session['user_id'], valid_words, total_score)
        return jsonify({'success': True, 'score': total_score})
    except Exception as e:
        print(f"Submit Turn Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/private-match/invite/accept', methods=['POST'])
@login_required
def accept_match_invite():
    data = request.json
    invite_id = data.get('invite_id')
    action = data.get('action', 'accept')
    
    conn = private_match_manager.get_db()
    invite = conn.execute('SELECT * FROM match_invites WHERE id = ? AND recipient_username = ?', (invite_id, session['username'])).fetchone()
    if invite:
        if action == 'accept':
            match_id = invite[1]
            conn.execute('INSERT OR IGNORE INTO private_match_players (match_id, user_id, username) VALUES (?, ?, ?)',
                        (match_id, session['user_id'], session['username']))
        
        # Always delete invite after action
        conn.execute('DELETE FROM match_invites WHERE id = ?', (invite_id,))
        conn.commit()
    conn.close()
    return jsonify({'success': True})

@app.route('/api/private-match/rematch', methods=['POST'])
@login_required
def rematch_private_match():
    data = request.json
    old_match_id = data.get('match_id')
    
    conn = private_match_manager.get_db()
    conn.row_factory = sqlite3.Row
    
    # 1. Get Old Match Params
    old_match = conn.execute('SELECT * FROM private_matches WHERE id = ?', (old_match_id,)).fetchone()
    if not old_match:
        conn.close()
        return jsonify({'error': 'Match not found'}), 404
        
    parameters = json.loads(old_match['parameters'])
    
    # 2. Get Old Participants (excluding creator if they are the one requesting, to avoid dupe, but create_match handles creator separate)
    # Actually create_match expects a list of OTHER participants.
    # We need to find everyone who was in the old match EXCEPT the current user (who will be the new creator).
    
    old_players = conn.execute('SELECT * FROM private_match_players WHERE match_id = ?', (old_match_id,)).fetchall()
    
    participants = []
    for p in old_players:
        if p['user_id'] == session['user_id'] or p['is_ai']:
            continue # Skip self (added as creator) and AI bots (Solo-only)
            
        part = {
            'username': p['username'],
            'is_ai': bool(p['is_ai']),
            'ai_rating': p['ai_rating']
        }
        participants.append(part)
        
    conn.close()
    
    # 3. Create New Match
    try:
        new_match_id = private_match_manager.create_match(
            creator_id=session['user_id'],
            match_type='with_friends',
            parameters=parameters,
            participants=participants
        )
        return jsonify({'success': True, 'new_match_id': new_match_id})
    except Exception as e:
        print(f"Rematch Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/private-match/history/<int:match_id>', methods=['GET'])
@login_required
def get_private_match_history(match_id):
    conn = private_match_manager.get_db()
    conn.row_factory = sqlite3.Row
    # Fetch turns for all rounds for this match
    turns = conn.execute('''
        SELECT t.*, u.username, r.board_data, r.bonus_word, r.round_number
        FROM private_match_turns t
        JOIN private_match_rounds r ON t.match_id = r.match_id AND t.round_number = r.round_number
        LEFT JOIN users u ON t.user_id = u.id
        WHERE t.match_id = ?
        ORDER BY t.round_number DESC, t.score DESC
        LIMIT 25
    ''', (match_id,)).fetchall()
    
    # We might have AI bots, their IDs are negative and not in users table
    # Let's fix usernames for AI
    results = []
    players = conn.execute('SELECT user_id, username FROM private_match_players WHERE match_id = ?', (match_id,)).fetchall()
    p_map = {p['user_id']: p['username'] for p in players}
    
    for row in turns:
        d = dict(row)
        d['username'] = p_map.get(d['user_id'], d['username'] or "AI Bot")
        d['submitted_words'] = json.loads(d['submitted_words'])
        d['board'] = json.loads(d['board_data'])
        results.append(d)
        
    conn.close()
    return jsonify(results)

def room_tick_worker():
    """Background worker to advance room states without needing a client request."""
    from game_room import room_manager
    while True:
        try:
            # Create a copy of values to avoid concurrent modification errors
            rooms = list(room_manager.rooms.values())
            for room in rooms:
                # 1. Update state (active -> intermission transitions)
                room.check_and_update_state()
                
                # 2. Progress through intermission milestones
                if room.state == 'intermission':
                    milestone = room.get_next_round_milestone()
                    if milestone == 'spinner':
                        room_manager.generate_spinner_params(room.room_id, reveal=False)
                    elif milestone == 'easy_fallback':
                        if not getattr(room, 'easy_fallback_applied', False):
                            room.easy_fallback_applied = True
                            threading.Thread(target=room_manager.apply_easy_fallback_and_search, args=(room.room_id,), daemon=True).start()
                    elif milestone == 'reveal':
                        room_manager.generate_spinner_params(room.room_id, reveal=True)
                    elif milestone == 'search':
                        room_manager.start_board_search(room.room_id)
                    elif milestone == 'start' and not room.starting_round:
                        # Auto-start next round precisely
                        print(f"[RoomTickWorker] Auto-advancing room {room.room_id} to new round")
                        threading.Thread(target=room_manager.start_next_round, args=(room.room_id,), daemon=True).start()
            
        except Exception as e:
            import traceback
            print(f"[RoomTickWorker] CRITICAL ERROR: {e}")
            traceback.print_exc()
            time.sleep(10) # Wait longer on error
            
        time.sleep(2) # Polling every 2s for better response

@app.route('/privacy')
def privacy_policy():
    return render_template('privacy.html')

@app.route('/<path:path>')
def static_files(path):
    if path.startswith('api/'):
        return jsonify({'error': 'Resource not found'}), 404
    return send_from_directory('static', path)

def preload_dictionaries():
    print("[Preload] Starting dictionary preloading...")
    try:
        load_tools_dictionary('ALL')
        load_tools_dictionary('NWL')
        load_tools_dictionary('CSW')
        print("[Preload] Dictionary preloading complete.")
    except Exception as e:
        print(f"[Preload] Error preloading dictionaries: {e}")

# Disable memory-intensive preloading in container environment
# threading.Thread(target=preload_dictionaries, daemon=True).start()

if os.environ.get('PREGEN_SEED_ON_BOOT') == '1':
    try:
        from board_generator import seed_pregenerated_cache_bg
        seed_pregenerated_cache_bg()
    except Exception as e:
        print(f"[AppInit] Error starting pregeneration bootstrapper: {e}")

def prewarm_subanagrams_bg():
    def _warm():
        import time
        time.sleep(2.0)
        try:
            from subanagrams_generator import get_subanagrams_dict
            print("[Prewarm] Pre-loading Subanagrams CSW dictionary in background...")
            get_subanagrams_dict('CSW', use_added_words=False)
            print("[Prewarm] Subanagrams dictionary ready. Pre-initializing public singleton...")
            room_manager.create_room('pub_v2_subanagrams_subanagrams_120', 'subanagrams', 120, 'subanagrams', 0, 9999, is_private=False)
            print("[Prewarm] pub_v2_subanagrams_subanagrams_120 ready and active.")
        except Exception as e:
            print(f"[Prewarm] Error prewarming subanagrams: {e}")
    threading.Thread(target=_warm, daemon=True).start()

try:
    prewarm_subanagrams_bg()
except Exception as e:
    print(f"[AppInit] Error starting subanagrams prewarm: {e}")

def memory_trim_bg():
    """Linux only: periodically hand freed heap pages back to the OS (glibc malloc_trim) to cap RSS growth."""
    import sys
    if not sys.platform.startswith('linux'):
        return
    def _trim():
        import time, ctypes, gc, collections
        try:
            libc = ctypes.CDLL('libc.so.6')
        except Exception as e:
            print(f"[MemTrim] libc unavailable: {e}")
            return
        _ticks = 0
        # Once startup loading has settled, move the huge long-lived dictionary/trie object graph out of the
        # garbage collector's view so full GC passes no longer stall every request thread for seconds.
        time.sleep(75)
        try:
            gc.collect()
            gc.freeze()
            print("[MemTrim] gc.freeze() applied after startup load.")
        except Exception as e:
            print(f"[MemTrim] gc.freeze error: {e}")
        while True:
            time.sleep(45)
            _ticks += 1
            try:
                libc.malloc_trim(0)
            except Exception as e:
                print(f"[MemTrim] error: {e}")
            # Every ~15 min log RSS + the most numerous object types, to locate memory growth
            if _ticks % 20 == 0:
                try:
                    with open('/proc/self/statm') as _f:
                        _rss_mb = int(_f.read().split()[1]) * 4096 / 1e6
                    _cnt = collections.Counter(type(o).__name__ for o in gc.get_objects())
                    print(f"[MemDiag] rss={_rss_mb:.0f}MB top_types={_cnt.most_common(10)}")
                except Exception as e:
                    print(f"[MemDiag] error: {e}")
    threading.Thread(target=_trim, daemon=True).start()

try:
    memory_trim_bg()
except Exception as e:
    print(f"[AppInit] Error starting memory trim: {e}")

def prewarm_public_rooms_bg():
    """Create the default public accumulative rooms at boot so the first user doesn't wait on cold board generation."""
    def _warm():
        import time
        time.sleep(6.0)
        for rid, dims in (('pub_v2_accumulative_4x4_45', '4x4'), ('pub_v2_accumulative_4x6_45', '4x6')):
            try:
                room_manager.create_room(rid, 'accumulative', 45, dims, 0, 9999, is_private=False)
                print(f"[Prewarm] {rid} ready.")
            except Exception as e:
                print(f"[Prewarm] Error prewarming {rid}: {e}")
            time.sleep(3.0)
    threading.Thread(target=_warm, daemon=True).start()

try:
    prewarm_public_rooms_bg()
except Exception as e:
    print(f"[AppInit] Error starting public rooms prewarm: {e}")

def prewarm_word_charts_bg():
    import threading, time
    def _warm():
        time.sleep(4)
        try:
            import tally_divisions as td
            _compute_word_chart_distributions()
            td.get_division_examples('ALL')
            print("[Prewarm] Word Charts & Tally Division examples cache ready.")
        except Exception as e:
            print(f"[Prewarm] Error prewarming word charts: {e}")
    threading.Thread(target=_warm, daemon=True).start()

try:
    prewarm_word_charts_bg()
except Exception as e:
    print(f"[AppInit] Error starting word charts prewarm: {e}")

if __name__ == '__main__':
    # Background room advancer is now handled by RoomManager's internal thread
    print("[Main] Background Room Advancer consolidated into RoomManager.")

    print('Morpheme server running on http://localhost:5001')
    try:
        from waitress import serve
        serve(
            app,
            host='0.0.0.0',
            port=5001,
            threads=32,
            connection_limit=500,
            channel_timeout=30,
            cleanup_interval=10,
            backlog=512,
            asyncore_use_poll=True
        )
    except Exception as e:
        print(f"Server startup error: {e}. Attempting fallback...")
        from waitress import serve
        serve(app, host='0.0.0.0', port=5001, threads=32, connection_limit=1000, channel_timeout=20, asyncore_use_poll=True)

