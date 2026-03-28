import os
import threading
import subprocess

from flask import Blueprint, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

controller_bp = Blueprint("controller", __name__, url_prefix="/api")

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs/live"
ALLOWED_EXTENSIONS = {"csv", "zip"}

# In-memory state (for demo; use a DB or cache for production)
controller_state = {
    "status": "idle",
    "message": "",
    "output_files": [],
    "n_sims": 0,
    "data_path": None,
    "api_key": None,
    "env_ready": False,
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@controller_bp.route("/set_api_key", methods=["POST"])
def set_api_key():
    data = request.get_json(silent=True) or {}
    api_key = data.get("api_key")

    if not api_key:
        return jsonify({"error": "No API key provided"}), 400

    with open(".env", "a", encoding="utf-8") as f:
        f.write(f"\nOPENAI_API_KEY={api_key}\n")

    os.environ["OPENAI_API_KEY"] = api_key
    controller_state["api_key"] = api_key
    controller_state["message"] = "API key set."

    return jsonify({"message": "API key set."})


@controller_bp.route("/activate_env", methods=["POST"])
def activate_env():
    controller_state["message"] = "Setting up Python environment..."

    try:
        if not os.path.exists(".venv"):
            subprocess.check_call(["python3", "-m", "venv", ".venv"])

        pip_path = os.path.join(".venv", "bin", "pip")
        subprocess.check_call([pip_path, "install", "-r", "requirements.txt"])

        controller_state["env_ready"] = True
        controller_state["message"] = "Environment ready."

        return jsonify({"message": "Environment ready."})

    except Exception as e:
        controller_state["env_ready"] = False
        controller_state["message"] = f"Environment setup failed: {e}"
        return jsonify({"error": str(e)}), 500


@controller_bp.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        controller_state["data_path"] = file_path
        controller_state["status"] = "uploaded"
        controller_state["message"] = f"File {filename} uploaded."

        return jsonify({"message": "File uploaded", "filename": filename})

    return jsonify({"error": "Invalid file type"}), 400


@controller_bp.route("/run", methods=["POST"])
def run_pipeline():
    data = request.get_json(silent=True) or {}
    n_sims = int(data.get("n_sims", 10))
    data_path = controller_state.get("data_path")

    if not data_path:
        return jsonify({"error": "No dataset uploaded"}), 400

    controller_state["status"] = "running"
    controller_state["n_sims"] = n_sims
    controller_state["message"] = "Simulation running..."

    def run_job():
        try:
            os.makedirs(OUTPUT_FOLDER, exist_ok=True)
            cmd = (
                f"PYTHONPATH=. python scripts/build_live_outputs.py "
                f"--data-path {data_path} "
                f"--output-dir {OUTPUT_FOLDER} "
                f"--n-sims {n_sims}"
            )
            result = os.system(cmd)

            if result == 0:
                controller_state["status"] = "done"
                controller_state["message"] = "Simulation complete."
                controller_state["output_files"] = os.listdir(OUTPUT_FOLDER)
            else:
                controller_state["status"] = "error"
                controller_state["message"] = "Simulation failed."

        except Exception as e:
            controller_state["status"] = "error"
            controller_state["message"] = str(e)

    threading.Thread(target=run_job, daemon=True).start()

    return jsonify({"message": "Simulation started", "n_sims": n_sims})


@controller_bp.route("/status", methods=["GET"])
def status():
    return jsonify(controller_state)


@controller_bp.route("/download/<filename>", methods=["GET"])
def download(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)


@controller_bp.route("/reset", methods=["POST"])
def reset():
    controller_state["status"] = "idle"
    controller_state["message"] = "Reset complete."
    controller_state["output_files"] = []
    controller_state["n_sims"] = 0
    controller_state["data_path"] = None

    return jsonify({"message": "State reset."})


@controller_bp.route("/first_round_matchups", methods=["GET"])
def first_round_matchups():
    from app.services.data_service import service

    data = service.get_first_round().to_dict(orient="records")
    return jsonify(data)