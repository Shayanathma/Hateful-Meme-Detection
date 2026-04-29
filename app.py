import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
import numpy as np
import io
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import easyocr

# -------------------------
# DEVICE
# -------------------------
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# -------------------------
# ADAPTER BLOCK
# -------------------------
class AdapterBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.net(x)

# -------------------------
# CROSS MODAL FUSION
# -------------------------
class CrossModalFusion(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()

        self.img_to_txt = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.txt_to_img = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )

        self.norm_img = nn.LayerNorm(dim)
        self.norm_txt = nn.LayerNorm(dim)

    def forward(self, img, txt):
        img_seq = img.unsqueeze(1)
        txt_seq = txt.unsqueeze(1)

        img_ctx, _ = self.img_to_txt(img_seq, txt_seq, txt_seq)
        img_out = self.norm_img(img + img_ctx.squeeze(1))

        txt_ctx, _ = self.txt_to_img(txt_seq, img_seq, img_seq)
        txt_out = self.norm_txt(txt + txt_ctx.squeeze(1))

        fused = torch.cat([img_out, txt_out, img_out * txt_out], dim=-1)
        return fused

# -------------------------
# FINAL MODEL
# -------------------------
class HatefulMemeModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")

        D = 768

        self.img_adapter = AdapterBlock(D, D)
        self.txt_adapter = AdapterBlock(D, D)

        self.fusion = CrossModalFusion(dim=D, heads=8)

        self.classifier = nn.Sequential(
            nn.Linear(3 * D, 512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.375),
            nn.Linear(256, 1),
        )

        # needed for checkpoint compatibility
        self.img_only_head = nn.Linear(D, 1)
        self.txt_only_head = nn.Linear(D, 1)

    def forward(self, input_ids, attention_mask, pixel_values):
        outputs = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values
        )

        img_feat = outputs.image_embeds
        txt_feat = outputs.text_embeds

        img_feat = F.normalize(img_feat, dim=-1)
        txt_feat = F.normalize(txt_feat, dim=-1)

        img = self.img_adapter(img_feat)
        txt = self.txt_adapter(txt_feat)

        fused = self.fusion(img, txt)

        logit = self.classifier(fused)

        return logit

# -------------------------
# LOAD PROCESSOR
# -------------------------
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

# -------------------------
# LOAD ENSEMBLE MODELS
# -------------------------
print("Loading ensemble models...")

model_paths = [
    "./models/best_model_seed42.pt",
    "./models/best_model_seed55.pt",
    "./models/best_model_seed68.pt"
]

models = []

for path in model_paths:
    model = HatefulMemeModel().to(DEVICE)

    sd = torch.load(path, map_location=DEVICE)

    # strict=False required for compatibility
    model.load_state_dict(sd, strict=False)

    model.eval()
    models.append(model)

print(" Models loaded successfully!")

# -------------------------
# OCR READER (FIXED DEVICE)
# -------------------------
print("Loading OCR engine...")
ocr_reader = easyocr.Reader(["en"], gpu=False)
print(" OCR engine loaded successfully!")

# -------------------------
# PREDICTION FUNCTION
# -------------------------
def run_ensemble_prediction(image, text):
    text = text.strip()

    inputs = processor(
        text=[text],
        images=image,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)
    pixel_values = inputs["pixel_values"].to(DEVICE)

    preds = []

    with torch.no_grad():
        for model in models:
            logit = model(input_ids, attention_mask, pixel_values)
            prob = torch.sigmoid(logit).item()
            preds.append(prob)

    final_prob = float(np.mean(preds))

    return {
        "label": "Hateful Meme" if final_prob > 0.5 else "Not Hateful",
        "confidence": final_prob if final_prob > 0.5 else (1 - final_prob),
        "hateful_probability": final_prob,
        "non_hateful_probability": 1 - final_prob,
        "individual_model_probs": [float(p) for p in preds],
    }

# -------------------------
# OCR
# -------------------------
def extract_text_from_image(image: Image.Image):
    image_np = np.array(image)
    extracted = ocr_reader.readtext(image_np, detail=0, paragraph=True)

    if not extracted:
        return ""

    return " ".join([str(x).strip() for x in extracted if str(x).strip()])

# -------------------------
# FASTAPI APP
# -------------------------
app = FastAPI(title="Hateful Meme Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "models_loaded": len(models)
    }

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    text_override: str = Form(default="")
):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image_bytes = await image.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except:
        raise HTTPException(status_code=400, detail="Invalid image file")

    manual_text = text_override.strip()

    if manual_text:
        used_text = manual_text
        extracted_text = ""
    else:
        extracted_text = extract_text_from_image(pil_image)
        used_text = extracted_text.strip()

        # FIX: allow empty text fallback
        if not used_text:
            used_text = ""

    prediction = run_ensemble_prediction(pil_image, used_text)

    prediction["used_text"] = used_text
    prediction["extracted_text"] = extracted_text

    return prediction

# -------------------------
# RUN SERVER
# -------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)