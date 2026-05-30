# app.py
"""
Hybrid Pipeline:
- Webcam: Reflex Agent (fast, real-time)
- Image: LLM Agent (Ollama llama3.1:8b)
- Video: LLM Agent every N frames

Fixes:
- Removes LLM from webcam loop (no freezing)
- Keeps intelligent LLM reasoning for images/videos
"""

import os
import io
import time
import json
import threading
import requests
from pathlib import Path
from typing import Dict, Optional, List

from flask import Flask, render_template, Response, request, send_file, jsonify
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import timm
from ultralytics import YOLO
from groq import Groq

# ----------------------------------------------
# PATH CONFIGS (same as your previous file)
# ----------------------------------------------

ROOT = Path(__file__).parent.resolve()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GROQ_API_KEY = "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"

YOLO_MODEL_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\YOLO_Final.pt"
YOLO_MODEL8_NANO_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\YOLOv8Nano.pt"
YOLO_MODEL8_LARGE_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\YOLOv8Large.pt"
YOLO_MODEL11_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\yolo11m.pt"

VIT_MODEL_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\ViT_Model_Final.pth"
VIT_MODEL_SMALL_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\ViT_Model_Final_Small.pth"
VIT_MODEL_LARGE_PATH = r"G:\university\MS_3rd_Semester\Thesis\Fruit Dashboard Flask\models\ViT_Model_Final_Large.pth"

# ----------------------------------------------
# OLLAMA CONFIG
# ----------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "phi3:mini"
OLLAMA_TIMEOUT = 18

# ----------------------------------------------
# MODEL POOLS
# ----------------------------------------------

YOLO_MODELS_CONFIG = {
    "fast": YOLO_MODEL8_NANO_PATH,
    "balanced": YOLO_MODEL_PATH,
    "accurate": YOLO_MODEL8_LARGE_PATH,
    "yolo11": YOLO_MODEL11_PATH,
}

VIT_MODELS_CONFIG = {
    "small": VIT_MODEL_SMALL_PATH,
    "base": VIT_MODEL_PATH,
    "large": VIT_MODEL_LARGE_PATH,
}

CLASS_NAMES = [
    "freshapple", "freshbanana", "freshorange",
    "rottenapple", "rottenbanana", "rottenorange"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ----------------------------------------------
# LOAD YOLO MODELS
# ----------------------------------------------

YOLO_MODELS = {}
for k, p in YOLO_MODELS_CONFIG.items():
    if os.path.exists(p):
        YOLO_MODELS[k] = YOLO(p)

if not YOLO_MODELS:
    YOLO_MODELS["fast"] = YOLO("yolov8n.pt")

# ----------------------------------------------
# LOAD VIT MODELS
# ----------------------------------------------

def create_vit(variant: str):
    return timm.create_model(variant, pretrained=False, num_classes=len(CLASS_NAMES))

VIT_MODELS = {}
vit_variants = {
    "small": "vit_small_patch16_224",
    "base": "vit_base_patch16_224",
    "large": "vit_large_patch16_224",
}

for key, variant in vit_variants.items():
    m = create_vit(variant)
    weights = VIT_MODELS_CONFIG.get(key)
    if os.path.exists(weights):
        state = torch.load(weights, map_location=DEVICE)
        if isinstance(state, dict):
            try:
                m.load_state_dict(state, strict=False)
            except:
                cleaned = {k.replace("module.", ""): v for k, v in state.items()}
                m.load_state_dict(cleaned, strict=False)
        else:
            m = state
    m.to(DEVICE).eval()
    VIT_MODELS[key] = m

# ----------------------------------------------
# CLASSIFICATION HELPER
# ----------------------------------------------

def classify_crop(crop, vit):
    img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    x = transform(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = vit(x)
        _, pred = torch.max(out, 1)
        label = CLASS_NAMES[pred.item()]

    fruit = "Apple" if "apple" in label else "Banana" if "banana" in label else "Orange"
    freshness = "Fresh" if "fresh" in label else "Rotten"
    return f"{fruit} - {freshness}"

# ----------------------------------------------
# REFLEX AGENT (FAST)
# ----------------------------------------------

class ReflexAgent:
    """Fast, rule-based agent used ONLY for the live webcam."""
    def select_yolo(self, brightness, fps):
        if brightness < 60:
            return "accurate"
        if fps < 10:
            return "fast"
        return "balanced"

    def select_vit(self, brightness, fps):
        if brightness < 60:
            return "large"
        if fps < 10:
            return "small"
        return "base"

reflex = ReflexAgent()

# ----------------------------------------------
# LLM AGENT (ONLY FOR IMAGE/VIDEO)
# ----------------------------------------------

class LLMSelector:
    def __init__(self):
        self.last_choice = {"yolo": "balanced", "vit": "base"}

    def _prompt(self, info):
        return f"""
You are an AI model orchestrator. Analyze signal info:

{json.dumps(info, indent=2)}

YOLO models available: {list(YOLO_MODELS.keys())}
ViT models available: {list(VIT_MODELS.keys())}

Choose the best YOLO and ViT for accurate fruit detection + freshness classification.

Respond ONLY in JSON:
{{"yolo": "...", "vit": "...", "reason": "..." }}
"""

    def select(self, info):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "prompt": self._prompt(info)},
                timeout=OLLAMA_TIMEOUT
            ).json()

            text = resp.get("response", "")
            parsed = json.loads(text)

            y = parsed.get("yolo")
            v = parsed.get("vit")

            if y not in YOLO_MODELS: y = "balanced"
            if v not in VIT_MODELS: v = "base"

            self.last_choice = {"yolo": y, "vit": v}
            print("LLM chose:", self.last_choice)
            return self.last_choice

        except Exception as e:
            print("LLM failed, using fallback. Error:", e)
            return self.last_choice

llm = LLMSelector()

class InferenceAgent:
    def __init__(self, api_key):
        # self.url = "http://localhost:11434/api/generate"
        self.client = Groq(api_key=api_key)
        self.latest_report = "System online. Waiting for analysis..."
        self.is_processing = False
        self.model = "llama-3.1-8b-instant"

    def generate_report(self, detections):
        """
        Offloads the report generation to Groq Cloud.
        """
        if not detections:
            return "No fruits were detected in the frame."

        # Simplify the detection list for the prompt
        summary_str = ", ".join([f"{d['condition']} {d['fruit']}" for d in detections])

        prompt = f"""
        Role: AI Fruit Quality Inspector
        Data: {summary_str}
        
        Task: 
        1. Summarize the count and freshness of each fruit type.
        2. Provide a brief health/quality observation.
        3. Give a clear recommendation (keep, discard, or process).
        
        Style: Professional, concise, 3 sentences max.
        """

    # def generate_report(self, detections):
        try:
            # This call happens on Groq's servers, not your local GPU
            chat_completion = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.5,
                max_tokens=150
            )
            return chat_completion.choices[0].message.content

        except Exception as e:
            print(f"Cloud Agent Error: {e}")
            # Reliable fallback logic that uses zero computation
            return self.generate_fast_fallback(detections)
        
    def generate_report_async(self, detections):
        """Asynchronous call for Webcam/Video - updates in background."""
        if self.is_processing or not detections:
            return

        def task():
            self.is_processing = True
            report = self.generate_report(detections)
            self.latest_report = report
            self.is_processing = False

        threading.Thread(target=task, daemon=True).start()

    def _build_prompt(self, detections):
        summary = ", ".join([f"{d['condition']} {d['fruit']}" for d in detections])
        return f"""
        Role: AI Fruit Quality Inspector.
        Data: {summary}
        Task: Provide a 2-sentence summary of the count and condition. 
        Advise if action (like removal) is needed.
        """

    def generate_fast_fallback(self, detections):
        if not detections:
            return "No fruits detected."

        summary = {}
        for d in detections:
            key = (d["fruit"], d["condition"])
            summary[key] = summary.get(key, 0) + 1

        total = sum(summary.values())

        lines = [f"{total} fruit(s) detected.\n"]
        for (fruit, condition), count in summary.items():
            if condition.lower() == "fresh":
                lines.append(f"{count} {fruit}(s) are fresh and good for consumption.")
            else:
                lines.append(f"{count} {fruit}(s) are rotten and should be discarded.")

        if any(c == "rotten" for (_, c) in summary.keys()):
            lines.append("\nRecommendation: Separate rotten fruits to prevent contamination.")
        else:
            lines.append("\nRecommendation: All fruits are in good condition.")

        return "\n".join(lines)
    
    def run_llm_async(self, detections):
        def task():
            report = inference_agent.generate_report(detections)
            print("\n🧠 LLM FINAL REPORT:\n", report)

        threading.Thread(target=task).start()
        
inference_agent = InferenceAgent(api_key=GROQ_API_KEY)

# ----------------------------------------------
# CAMERA THREAD
# ----------------------------------------------

class VideoCamera:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.running = True
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            ret, f = self.cap.read()
            if ret:
                self.frame = f

    def get(self):
        return None if self.frame is None else self.frame.copy()

camera = VideoCamera(0)

# ----------------------------------------------
# MJPEG STREAM (WEBCAM) — REFLEX ONLY
# ----------------------------------------------

_recent = []

def fps_calc():
    now = time.time()
    _recent.append(now)

    # keep last 10 timestamps
    if len(_recent) > 10:
        _recent.pop(0)

    # Not enough data → return safe default FPS
    if len(_recent) < 2:
        return 30.0

    dt = _recent[-1] - _recent[0]
    if dt == 0:
        return 30.0  # avoid division by zero

    return len(_recent) / dt

last_report_time = 0

def gen_frames():
    global last_report_time
    while True:
        frame = camera.get()
        if frame is None:
            continue

        fps = fps_calc()
        brightness = float(np.mean(frame))

        # REFLEX agent chooses models
        yolo_key = reflex.select_yolo(brightness, fps)
        vit_key = reflex.select_vit(brightness, fps)

        yolo = YOLO_MODELS[yolo_key]
        vit = VIT_MODELS[vit_key]

        results = yolo(frame, conf=0.5)[0]
        current_detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            label = classify_crop(crop, vit)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} [{yolo_key},{vit_key}]",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,0,255), 2)
            
            # Prepare data for Agent 2
            f_type, f_cond = label.split(" - ")
            current_detections.append({"fruit": f_type, "condition": f_cond})

        # Trigger Cloud Agent 2 every 10 seconds asynchronously
        now = time.time()
        if now - last_report_time > 10 and current_detections:
            inference_agent.generate_report_async(current_detections)
            last_report_time = now

        # Overlay latest report snippet on feed
        # cv2.putText(frame, f"AI Insight: {inference_agent.latest_report[:50]}...", 
        #             (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ret, buf = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

# ----------------------------------------------
# IMAGE UPLOAD — USES LLM
# ----------------------------------------------

def process_image(img):
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    info = {
        "brightness": float(np.mean(frame)),
        "resolution": frame.size,
    }

    choice = llm.select(info)
    yolo = YOLO_MODELS[choice["yolo"]]
    vit = VIT_MODELS[choice["vit"]]

    results = yolo(frame, conf=0.5)[0]

    detections_summary = []

    for b in results.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        label = classify_crop(crop, vit)

        # Parse label → structured format
        fruit, condition = label.split(" - ")
        detections_summary.append({
            "fruit": fruit,
            "condition": condition
        })

        cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame, f"{label} [{choice['yolo']},{choice['vit']}]",
                    (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,0,255),2)
        
    # Agent 2 → Inference
    if detections_summary:
        report = inference_agent.generate_report(detections_summary)
        # inference_agent.run_llm_async(detections_summary)
    else:
        report = "No fruits detected."

    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), report

# ----------------------------------------------
# VIDEO UPLOAD — LLM EVERY 20 FRAMES
# ----------------------------------------------

def process_video(in_path, out_path):
    cap = cv2.VideoCapture(str(in_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    w = int(cap.get(3))
    h = int(cap.get(4))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (w,h))

    frame_count = 0
    choice = {"yolo": "balanced", "vit": "base"}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 20 == 0:
            info = {
                "brightness": float(np.mean(frame)),
                "resolution": frame.size,
            }
            choice = llm.select(info)

        yolo = YOLO_MODELS[choice["yolo"]]
        vit = VIT_MODELS[choice["vit"]]

        results = yolo(frame, conf=0.5)[0]
        for b in results.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            label = classify_crop(crop, vit)
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame, f"{label} [{choice['yolo']},{choice['vit']}]",
                        (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,(0,0,255),2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    return out_path

# ----------------------------------------------
# FLASK APP
# ----------------------------------------------

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_ai_report")
def get_ai_report():
    """Poll this endpoint from your frontend to update the analysis box."""
    return jsonify({"report": inference_agent.latest_report,"status": "processing" if inference_agent.is_processing else "idle"})

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/process_image", methods=["POST"])
def upload_image():
    try:
        file = request.files["image"]
        img = Image.open(file.stream).convert("RGB")
        result, report = process_image(img)

        buf = io.BytesIO()
        result.save(buf, format="PNG")
        buf.seek(0)

        return {
            "image": buf.getvalue().hex(),
            "analysis": report
        }
    except Exception as e:
        print("❌ IMAGE ERROR:", e)   # ADD THIS
        return f"Error: {e}", 500

@app.route("/process_video", methods=["POST"])
def upload_video():
    file = request.files["video"]
    in_path = ROOT / "input_tmp.mp4"
    out_path = ROOT / "output_tmp.mp4"
    file.save(str(in_path))

    process_video(in_path, out_path)
    return send_file(str(out_path), mimetype="video/mp4",
                     as_attachment=True, download_name="result.mp4")

if __name__ == "__main__":
    print("Server running: http://127.0.0.1:7860")
    app.run(host="0.0.0.0", port=7860, threaded=True)
