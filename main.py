import asyncio
import logging
import json
import io
import uuid
from typing import Dict, Any, List
from datetime import datetime
import numpy as np
import parselmouth
from scipy.io.wavfile import read as read_wav
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, Response, Query
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import gspread
from google.oauth2.service_account import Credentials
from pathlib import Path

# --- Constants & Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Load Vowel Targets from JSON file
VOWEL_TARGETS_FILE = Path(__file__).parent / "vowel_targets.json"
VOWEL_TARGETS = {}
if VOWEL_TARGETS_FILE.exists():
    with open(VOWEL_TARGETS_FILE, 'r', encoding='utf-8') as f:
        VOWEL_TARGETS = json.load(f)
else:
    logger.error(f"CRITICAL: Vowel targets file not found at {VOWEL_TARGETS_FILE}")

# Google Sheets Configuration
CREDENTIALS_FILE = Path(__file__).parent / "wyt-credentials.json"
SPREADSHEET_ID = "1nZ42gd0kCbCllUfoFkrd37VJjH_XgWwdqieMkEHzAaw"

# --- Static Files & Templates ---
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    return Response(status_code=204)

# --- Google Sheets Integration ---
async def update_spreadsheet(sheet_name: str, data_rows: List[List[Any]]):
    logger.info(f"Attempting to update Google Sheet: {sheet_name}")
    if not CREDENTIALS_FILE.exists():
        logger.error(f"Credentials file not found at: {CREDENTIALS_FILE}")
        return

    def blocking_io():
        try:
            scopes = ["https://www.googleapis.com/auth/spreadsheets"]
            creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
            client = gspread.authorize(creds)
            spreadsheet = client.open_by_key(SPREADSHEET_ID)

            try:
                worksheet = spreadsheet.worksheet(sheet_name)
                logger.info(f"Worksheet '{sheet_name}' found.")
            except gspread.WorksheetNotFound:
                worksheet = spreadsheet.add_worksheet(title=sheet_name, rows=100, cols=20)
                logger.info(f"Worksheet '{sheet_name}' created.")
                headers = ["Date", "Time", "RandomID", "Gender", "AgeGroup", "Average_F1", "Average_F2"]
                worksheet.append_row(headers)
                logger.info(f"Header row added to '{sheet_name}'.")

            worksheet.append_rows(data_rows)
            logger.info(f"{len(data_rows)} rows appended to '{sheet_name}'.")
        except Exception as e:
            logger.error(f"Failed to update Google Sheet during blocking I/O: {e}")

    try:
        await asyncio.to_thread(blocking_io)
    except Exception as e:
        logger.error(f"Failed to run Google Sheet update in thread: {e}")

# --- Connection Management ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, Dict[str, Any]] = {}

    async def connect(self, websocket: WebSocket, room_id: str, user_role: str, user_id: str, gender: str = None, age_group: str = None):
        await websocket.accept()
        logger.info(f"Attempting to connect: Room {room_id}, Role {user_role}, ID {user_id}")
        if room_id not in self.active_connections:
            self.active_connections[room_id] = {"teacher": None, "students": {}, "current_vowel": None, "current_target_object": None}

        if user_role == "teacher":
            self.active_connections[room_id]["teacher"] = websocket
            students_info = [{"id": student_data["id"]} for student_data in self.active_connections[room_id]["students"].values()]
            await websocket.send_json({"action": "existing_students", "students": students_info})
            logger.info(f"Teacher {user_id} connected to room {room_id}")
        else:
            self.active_connections[room_id]["students"][user_id] = {
                "ws": websocket,
                "id": user_id,
                "gender": gender,
                "age_group": age_group,
                "formant_data": {}
            }
            await self.broadcast_to_teacher(room_id, json.dumps({"action": "student_joined", "student_id": user_id}))
            logger.info(f"Student {user_id} (Gender: {gender}, Age: {age_group}) connected to room {room_id}")

    def disconnect(self, websocket: WebSocket, room_id: str, user_role: str, user_id: str):
        if room_id in self.active_connections:
            if user_role == "teacher":
                self.active_connections[room_id]["teacher"] = None
            elif user_id in self.active_connections[room_id]["students"]:
                del self.active_connections[room_id]["students"][user_id]
                asyncio.create_task(self.broadcast_to_teacher(room_id, json.dumps({"action": "student_left", "student_id": user_id})))

    async def broadcast_to_teacher(self, room_id: str, message: str):
        if room_id in self.active_connections and self.active_connections[room_id]["teacher"]:
            await self.active_connections[room_id]["teacher"].send_text(message)

    async def broadcast_to_students(self, room_id: str, message: str):
        if room_id in self.active_connections:
            for student_data in self.active_connections[room_id]["students"].values():
                await student_data["ws"].send_text(message)

manager = ConnectionManager()

# --- Audio Analysis ---
async def formant_analysis(audio_bytes: bytes, max_formant: int):
    try:
        wav_file = io.BytesIO(audio_bytes)
        sampling_rate, audio_data = read_wav(wav_file)

        if audio_data.dtype != np.float64:
            max_val = np.iinfo(audio_data.dtype).max if np.issubdtype(audio_data.dtype, np.integer) else 1.0
            audio_data = audio_data.astype(np.float64) / max_val

        sound = parselmouth.Sound(audio_data.flatten(), sampling_rate)
        pitch = sound.to_pitch()
        formant = sound.to_formant_burg(max_number_of_formants=5, maximum_formant=max_formant, window_length=0.025, pre_emphasis_from=50)
        sound_center_time = sound.get_total_duration() / 2.0
        pitch_value_at_center = pitch.get_value_at_time(sound_center_time)

        f1_server, f2_server = 0, 0
        if not np.isnan(pitch_value_at_center):
            f1_server = formant.get_value_at_time(1, sound_center_time)
            f2_server = formant.get_value_at_time(2, sound_center_time)

        return {
            "f1_server": f1_server if f1_server and not np.isnan(f1_server) else 0,
            "f2_server": f2_server if f2_server and not np.isnan(f2_server) else 0,
        }
    except Exception as e:
        logger.warning(f"Could not process audio chunk: {e}")
        return {"f1_server": 0, "f2_server": 0}

# --- FastAPI Endpoints ---
@app.get("/")
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "vowel_targets_json": json.dumps(VOWEL_TARGETS)})

@app.websocket("/ws/{room_id}/{user_role}/{user_id}")
async def websocket_endpoint(websocket: WebSocket, room_id: str, user_role: str, user_id: str, gender: str = Query(None), age_group: str = Query(None)):
    await manager.connect(websocket, room_id, user_role, user_id, gender, age_group)
    
    speaker_type = websocket.query_params.get("speaker_type", "성인 남자")
    max_formant = {"성인 남자": 5000, "성인 여자": 5500, "어린이": 6000}.get(speaker_type, 5000)

    try:
        while True:
            if user_role == "teacher":
                message_str = await websocket.receive_text()
                message_data = json.loads(message_str)
                
                if message_data.get("action") == "set_target":
                    previous_vowel = manager.active_connections[room_id].get("current_vowel")
                    if previous_vowel:
                        logger.info(f"Teacher changed vowel. Saving data for '{previous_vowel}'.")
                        rows_to_save = []
                        now = datetime.now()
                        date_str = now.strftime("%Y-%m-%d")
                        time_str = now.strftime("%H:%M:%S")

                        for student_id, student_data in manager.active_connections[room_id]["students"].items():
                            formant_values = student_data["formant_data"].get(previous_vowel, {"f1": [], "f2": []})
                            f1_vals = [f for f in formant_values["f1"] if f > 0]
                            f2_vals = [f for f in formant_values["f2"] if f > 0]

                            if f1_vals and f2_vals:
                                avg_f1 = np.mean(f1_vals)
                                avg_f2 = np.mean(f2_vals)
                                random_id = str(uuid.uuid4())
                                rows_to_save.append([
                                    date_str, time_str, random_id, student_data["gender"], student_data["age_group"], avg_f1, avg_f2
                                ])
                        if rows_to_save:
                            await update_spreadsheet(previous_vowel, rows_to_save)

                    # Set new target
                    vowel = message_data.get("vowel")
                    lang = message_data.get("lang")
                    speaker_group = message_data.get("speakerGroup")
                    target_object = VOWEL_TARGETS.get(lang, {}).get(speaker_group, {}).get(vowel)

                    manager.active_connections[room_id]["current_vowel"] = vowel
                    manager.active_connections[room_id]["current_target_object"] = target_object
                    
                    # Clear old data for all students
                    for student_data in manager.active_connections[room_id]["students"].values():
                        student_data["formant_data"] = {}

                await manager.broadcast_to_students(room_id, message_str)
            
            else: # user_role == "student"
                data = await websocket.receive_bytes()
                analysis_result = await formant_analysis(data, max_formant)
                
                await websocket.send_json(analysis_result)

                room = manager.active_connections.get(room_id)
                if room:
                    current_vowel = room.get("current_vowel")
                    target_object = room.get("current_target_object")
                    student_data = room["students"].get(user_id)

                    if student_data and current_vowel and target_object:
                        f1 = analysis_result.get("f1_server", 0)
                        f2 = analysis_result.get("f2_server", 0)

                        if f1 > 0 and f2 > 0:
                            # Check if the point is within the scoring threshold
                            distance = np.sqrt((f1 - target_object['F1'])**2 + (f2 - target_object['F2'])**2)
                            f1_radius = (target_object['F1_max'] - target_object['F1_min']) / 2
                            f2_radius = (target_object['F2_max'] - target_object['F2_min']) / 2
                            score_threshold = 5 * ((f1_radius + f2_radius) / 2)

                            logger.info(f"[Debug] Student {user_id}: Vowel={current_vowel}, F1={f1:.2f}, F2={f2:.2f}, Dist={distance:.2f}, Threshold={score_threshold:.2f}")

                            if distance < score_threshold:
                                logger.info(f"[Debug] PASSED: Appending data for {user_id}.")
                                if current_vowel not in student_data["formant_data"]:
                                    student_data["formant_data"][current_vowel] = {"f1": [], "f2": []}
                                
                                student_data["formant_data"][current_vowel]["f1"].append(f1)
                                student_data["formant_data"][current_vowel]["f2"].append(f2)
                            else:
                                logger.warning(f"[Debug] FAILED: Data for {user_id} is outside threshold.")

                teacher_payload = {"action": "student_data", "student_id": user_id, **analysis_result}
                await manager.broadcast_to_teacher(room_id, json.dumps(teacher_payload))

    except WebSocketDisconnect:
        manager.disconnect(websocket, room_id, user_role, user_id)
        logger.info(f"User {user_id} ({user_role}) disconnected from room {room_id}")
    except Exception as e:
        manager.disconnect(websocket, room_id, user_role, user_id)
        logger.error(f"An unexpected error occurred with user {user_id} in room {room_id}: {e}")