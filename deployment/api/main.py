from pathlib import Path

from fastapi import FastAPI, UploadFile

from trading_lstm_attention.config import load_config
from trading_lstm_attention.inference import DirectionPredictor

app = FastAPI(title="LSTM Attention Trading Inference API")
ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "config.yaml")
CHECKPOINT = ROOT / "models" / "checkpoints" / "lstm_attention.pt"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile) -> list[dict]:
    upload_path = ROOT / "artifacts" / "reports" / f"api_{file.filename}"
    upload_path.parent.mkdir(parents=True, exist_ok=True)
    upload_path.write_bytes(await file.read())
    result = DirectionPredictor(CONFIG, CHECKPOINT).predict_file(upload_path)
    return result.astype({"as_of_date": "str"}).to_dict(orient="records")

