from torchvision import transforms
from PIL import Image
import torch
import torchvision.models as models
import torch.nn as nn

EMOTIONS = ['angry+disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def load_effnet():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)
    model.load_state_dict(torch.load("models/effnet_model.pth", map_location="cpu"))
    model.eval()
    return model

effnet = load_effnet()

# Updated preprocessing
eff_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_face_effnet(image: Image.Image):
    img = eff_transform(image).unsqueeze(0)
    with torch.no_grad():
        out = effnet(img)
        idx = out.argmax(1).item()
    return EMOTIONS[idx]

def predict_image_emotion(image):
    raw = predict_face_effnet(image)
    if raw == "angry+disgust":
        return "angry"
    return raw
