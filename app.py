import io, os, tempfile
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from omnivoice import OmniVoice

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = None

def get_model():
    global model
    if model is None:
        model = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cpu",
            dtype=torch.float32,
        )
    return model

@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/tts")
async def tts(
    text: str = Form(...),
    ref_text: str = Form(""),
    ref_audio: UploadFile | None = File(None),
):
    kwargs = {"text": text}
    tmp_path = None
    if ref_audio is not None:
        suffix = os.path.splitext(ref_audio.filename or "ref.wav")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await ref_audio.read())
            tmp_path = tmp.name
        kwargs["ref_audio"] = tmp_path
        if ref_text.strip():
            kwargs["ref_text"] = ref_text.strip()
    try:
        audio = get_model().generate(**kwargs)
        buf = io.BytesIO()
        sf.write(buf, audio[0], 24000, format="WAV")
        return Response(content=buf.getvalue(), media_type="audio/wav")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
