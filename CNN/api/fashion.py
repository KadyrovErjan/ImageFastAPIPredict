from fastapi import UploadFile, File, HTTPException, APIRouter
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
from CNN.db.database import SessionLocal
from CNN.db.models import Fashion
from sqlalchemy.orm import Session
from fastapi import Depends

fashion_router = APIRouter(prefix='/fashion', tags=['FASHION'])

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = self.fc(x)
        return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FashionCNN()
model.load_state_dict(torch.load('fashion_cnn.pth', map_location=device))
model.to(device)
model.eval()


class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

@fashion_router.post("/predict/")
async def check_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="Файл кошулган жок")

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        result = class_names[pred]

        db_fashion = Fashion(image=image_data.hex(), predict=result)
        db.add(db_fashion)
        db.commit()
        db.refresh(db_fashion)

        return {"Answer": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))