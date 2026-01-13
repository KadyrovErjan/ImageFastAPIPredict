from fastapi import UploadFile, File, HTTPException, APIRouter
import torch
from torchvision import transforms
import torch.nn as nn
from CNN.db.database import SessionLocal
from CNN.db.models import Mnist
from sqlalchemy.orm import Session
from fastapi import Depends

mnist_router = APIRouter(prefix='/mnist', tags=['MNIST'])

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model_mnist.pth', map_location=device))
model.to(device)
model.eval()


from fastapi import UploadFile, File, HTTPException, APIRouter
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

mnist_router = APIRouter(prefix='/mnist', tags=['MNIST'])


class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model_mnist.pth', map_location=device))
model.to(device)
model.eval()


@mnist_router.post('/predict/')
async def check_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='Файл кошулган жок')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        db_mnist = Mnist(image=image_data.hex(), predict=str(pred))
        db.add(db_mnist)
        db.commit()
        db.refresh(db_mnist)

        return {'Answer': pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




