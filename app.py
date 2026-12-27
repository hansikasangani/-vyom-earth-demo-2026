
import streamlit as st
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

st.set_page_config(
    page_title="VYOM-EARTH",
    page_icon="🛰️",
    layout="wide"
)

class SatelliteCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


MODEL_PATH = str(Path(__file__).parent / "vyom_earth_verified.pth")

@st.cache_resource
def load_model():
    device = torch.device("cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model = SatelliteCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint["labels"]


st.title("🛰️ VYOM-EARTH")
st.subheader("AI-Powered Satellite Image Classification")

st.write(
    "Upload a satellite image to identify its land-cover category "
    "using our trained deep learning model."
)

st.info("Model: CNN | Dataset: EuroSAT | Test Accuracy: 83.22%")

uploaded_file = st.file_uploader(
    "Upload a satellite image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Satellite Image",
                 use_container_width=True)

    if st.button("Analyse Satellite Image"):

        model, labels = load_model()

        transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor()
        ])

        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)

        predicted_class = labels[prediction.item()]
        confidence_score = confidence.item() * 100

        with col2:
            st.success("Analysis Complete!")
            st.metric("Predicted Land Cover", predicted_class)
            st.metric("Prediction Confidence",
                      f"{confidence_score:.2f}%")

        st.subheader("Class-wise Prediction Probabilities")

        for label, probability in zip(labels, probabilities[0]):
            st.write(f"{label}: {probability.item()*100:.2f}%")
            st.progress(float(probability.item()))

st.divider()

st.caption(
    "MISSION VYOM | VYOM-EARTH | Satellite Image Classification"
)
