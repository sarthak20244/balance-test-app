import joblib
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import numpy as np
from scipy.spatial import ConvexHull
import math
import os

# Define the FastAPI app with descriptions
app = FastAPI(
    title="Comprehensive Fall Risk API",
    description="A unified API for fall detection and physical performance tests (TUG, Chair Stand, mCTISB)."
)

# --- Configuration (Based on your scripts) ---
MODEL_PATH = "lstm_model_fall.pth"
SCALER_PATH = "scaler.pkl"
SEQUENCE_LENGTH = 5
INPUT_DIM = 91
CONFIDENCE_THRESHOLD = 0.6 # For landmark visibility

# --- LSTM Model Architecture (from your 2.py) ---
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout_prob=0.3):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        # Using batch_first=True makes the input shape (batch, seq, feature)
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first=True, dropout=dropout_prob if layer_dim > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device).detach()
        c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).to(x.device).detach()
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        out = self.sigmoid(out)
        return out

# --- Pydantic model for input validation ---
class Landmark(BaseModel):
    x: float
    y: float
    z: Optional[float] = None
    visibility: Optional[float] = 1.0

# Corrected: This model is reverted to the original landmarks that produce 91 features
class LandmarkData(BaseModel):
    timestamp: Optional[float] = None
    NOSE: Optional[Landmark] = None
    LEFT_SHOULDER: Optional[Landmark] = None
    RIGHT_SHOULDER: Optional[Landmark] = None
    LEFT_ELBOW: Optional[Landmark] = None
    RIGHT_ELBOW: Optional[Landmark] = None
    LEFT_WRIST: Optional[Landmark] = None
    RIGHT_WRIST: Optional[Landmark] = None
    LEFT_HIP: Optional[Landmark] = None
    RIGHT_HIP: Optional[Landmark] = None
    LEFT_KNEE: Optional[Landmark] = None
    RIGHT_KNEE: Optional[Landmark] = None
    LEFT_ANKLE: Optional[Landmark] = None
    RIGHT_ANKLE: Optional[Landmark] = None
    LEFT_HEEL: Optional[Landmark] = None
    RIGHT_HEEL: Optional[Landmark] = None
    LEFT_FOOT_INDEX: Optional[Landmark] = None
    RIGHT_FOOT_INDEX: Optional[Landmark] = None
    LEFT_EYE: Optional[Landmark] = None
    RIGHT_EYE: Optional[Landmark] = None
    LEFT_EAR: Optional[Landmark] = None
    RIGHT_EAR: Optional[Landmark] = None

# --- Fall Detection Endpoint Input Model ---
class FallPredictionRequest(BaseModel):
    sequence: List[LandmarkData] = Field(..., description=f"A sequence of exactly {SEQUENCE_LENGTH} frames of landmark data.")

# --- Helper function for calculating angles (Corrected to handle dictionaries and missing data) ---
def calculate_angle(a: Optional[Dict], b: Optional[Dict], c: Optional[Dict]) -> float:
    """Calculates the angle between three landmarks, with robust type checking."""
    # Ensure inputs are dictionaries and not None
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(c, dict):
        return 0.0
    
    # Use .get() for safe access to coordinates, with default values if keys are missing
    a_vec = np.array([a.get('x', 0.0), a.get('y', 0.0), a.get('z', 0.0)])
    b_vec = np.array([b.get('x', 0.0), b.get('y', 0.0), b.get('z', 0.0)])
    c_vec = np.array([c.get('x', 0.0), c.get('y', 0.0), c.get('z', 0.0)])
    
    ba = a_vec - b_vec
    bc = c_vec - b_vec
    
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    if norm_ba == 0.0 or norm_bc == 0.0:
        return 0.0
        
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)
    return np.degrees(angle)

# --- Feature Extraction Logic (reverted to produce 91 features) ---
def _extract_features_from_landmarks(frame: LandmarkData) -> List[float]:
    """
    Extracts the 91 features (raw coords, angles, bounding box) that your LSTM model expects.
    This function mirrors the logic from your original script.
    """
    feature_vector = []
    
    # List of 20 relevant landmarks for fall detection
    landmark_names = ['NOSE', 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_ELBOW', 'RIGHT_ELBOW',
                      'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_HIP', 'RIGHT_HIP', 'LEFT_KNEE', 
                      'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE', 'LEFT_HEEL', 'RIGHT_HEEL', 
                      'LEFT_FOOT_INDEX', 'RIGHT_FOOT_INDEX', 'LEFT_EAR', 'RIGHT_EAR', 'LEFT_EYE']
    
    # This line is the source of the issue. frame.dict() returns a dictionary.
    landmarks = frame.dict(exclude_none=True)

    # 1. Add 80 raw joint features (20 landmarks * 4 components)
    for landmark_name in landmark_names:
        lm = landmarks.get(landmark_name, {'x': 0, 'y': 0, 'z': 0, 'visibility': 0})
        feature_vector.extend([lm['x'], lm['y'], lm['z'], lm['visibility']])
    
    # 2. Add 7 angle features (simplified)
    feature_vector.append(calculate_angle(landmarks.get('LEFT_SHOULDER'), landmarks.get('LEFT_ELBOW'), landmarks.get('LEFT_WRIST')))
    feature_vector.append(calculate_angle(landmarks.get('RIGHT_SHOULDER'), landmarks.get('RIGHT_ELBOW'), landmarks.get('RIGHT_WRIST')))
    feature_vector.append(calculate_angle(landmarks.get('LEFT_HIP'), landmarks.get('LEFT_KNEE'), landmarks.get('LEFT_ANKLE')))
    feature_vector.append(calculate_angle(landmarks.get('RIGHT_HIP'), landmarks.get('RIGHT_KNEE'), landmarks.get('RIGHT_ANKLE')))
    feature_vector.append(calculate_angle(landmarks.get('NOSE'), landmarks.get('LEFT_HIP'), landmarks.get('RIGHT_HIP')))
    feature_vector.append(calculate_angle(landmarks.get('LEFT_SHOULDER'), landmarks.get('LEFT_HIP'), landmarks.get('LEFT_KNEE')))
    feature_vector.append(calculate_angle(landmarks.get('RIGHT_SHOULDER'), landmarks.get('RIGHT_HIP'), landmarks.get('RIGHT_KNEE')))
    
    # 3. Add 4 bounding box features
    x_coords = [lm['x'] for lm in landmarks.values() if isinstance(lm, dict) and 'x' in lm]
    y_coords = [lm['y'] for lm in landmarks.values() if isinstance(lm, dict) and 'y' in lm]
    if x_coords and y_coords:
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        width = max_x - min_x
        height = max_y - min_y
        area = width * height
        aspect_ratio = height / width if width != 0 else 0
        feature_vector.extend([width, height, area, aspect_ratio])
    else:
        feature_vector.extend([0, 0, 0, 0])

    if len(feature_vector) != INPUT_DIM:
        raise ValueError(f"Feature vector length mismatch. Expected {INPUT_DIM}, but got {len(feature_vector)}")
            
    return feature_vector

# --- Load the model and scaler on startup ---
model = None
scaler = None

@app.on_event("startup")
def load_resources():
    """Load the pre-trained model and scaler when the application starts."""
    global model, scaler
    try:
        scaler = joblib.load(SCALER_PATH)
        print(f"Scaler loaded successfully from {SCALER_PATH}")
        hidden_dim = 32
        layer_dim = 1
        output_dim = 1
        model = LSTMModel(INPUT_DIM, hidden_dim, layer_dim, output_dim)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        model.eval()
        print(f"Model loaded successfully from {MODEL_PATH}")
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Required model or scaler file not found: {e}. Please ensure '{MODEL_PATH}' and '{SCALER_PATH}' are in the same directory.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model or scaler: {str(e)}")

# --- Fall Detection Endpoint ---
@app.post("/predict_fall")
def predict_fall(request: FallPredictionRequest):
    """
    Predicts whether a fall event is occurring based on a sequence of 5 raw landmark frames.
    """
    if len(request.sequence) != SEQUENCE_LENGTH:
        raise HTTPException(status_code=400, detail=f"Input sequence must have a length of {SEQUENCE_LENGTH}, but got {len(request.sequence)}.")
    
    try:
        extracted_features = [_extract_features_from_landmarks(frame) for frame in request.sequence]
        df_input = pd.DataFrame(extracted_features)
        scaled_features = scaler.transform(df_input)
        scaled_features = scaled_features.reshape(1, SEQUENCE_LENGTH, -1)
        input_tensor = torch.tensor(scaled_features, dtype=torch.float32)
        
        with torch.no_grad():
            output = model(input_tensor)
            
        prediction_prob = output.item()
        prediction = 1 if prediction_prob > 0.5 else 0
        
        return {
            "prediction": prediction,
            "prediction_probability": prediction_prob,
            "message": "Fall detected" if prediction == 1 else "No fall detected"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during fall prediction: {str(e)}")

# --- Physical Performance Test Logic ---

def calculate_tug_stages(landmarks_data: list, sitting_threshold: float):
    """
    Calculates the duration of the TUG test.
    """
    if not landmarks_data or len(landmarks_data) < 2:
        raise ValueError("Insufficient data to run TUG test.")
    
    initial_hip_y = (landmarks_data[0].LEFT_HIP.y + landmarks_data[0].RIGHT_HIP.y) / 2
    
    is_standing = False
    start_time = landmarks_data[0].timestamp
    end_time = None
    
    for frame in landmarks_data:
        hips_y = (frame.LEFT_HIP.y + frame.RIGHT_HIP.y) / 2
        
        if not is_standing and (initial_hip_y - hips_y) > sitting_threshold:
            is_standing = True
        
        if is_standing and (initial_hip_y - hips_y) < sitting_threshold * 0.5:
            end_time = frame.timestamp
            break
            
    if end_time is None:
        raise ValueError("TUG test not completed. Participant did not sit back down.")
        
    return {
        "total_time_seconds": end_time - start_time,
    }


def run_chair_stand_test(landmarks_data: list, sit_threshold: float, stand_threshold: float, arm_assist_tolerance: dict):
    """
    Calculates repetitions and arm assistance for a chair stand test.
    """
    reps_completed = 0
    arm_assistance_detected = False
    current_state = "sitting"
    
    for frame in landmarks_data:
        if frame.LEFT_HIP and frame.RIGHT_HIP and frame.LEFT_KNEE and frame.RIGHT_KNEE:
            hips_y = (frame.LEFT_HIP.y + frame.RIGHT_HIP.y) / 2
            
            if current_state == "sitting" and hips_y < stand_threshold:
                current_state = "standing"
            elif current_state == "standing" and hips_y > sit_threshold:
                reps_completed += 1
                current_state = "sitting"

            if not arm_assistance_detected and frame.LEFT_WRIST and frame.RIGHT_WRIST:
                lw, rw = frame.LEFT_WRIST, frame.RIGHT_WRIST
                lh, rh = frame.LEFT_HIP, frame.RIGHT_HIP
                lk, rk = frame.LEFT_KNEE, frame.RIGHT_KNEE
                
                left_assist = (lw.y > (lh.y - arm_assist_tolerance['Y_BELOW_HIP'])) and \
                              (abs(lw.x - lh.x) < arm_assist_tolerance['X_TOLERANCE'] or \
                               abs(lw.x - lk.x) < arm_assist_tolerance['X_TOLERANCE'])
                right_assist = (rw.y > (rh.y - arm_assist_tolerance['Y_BELOW_HIP'])) and \
                               (abs(rw.x - rh.x) < arm_assist_tolerance['X_TOLERANCE'] or \
                                abs(rw.x - rk.x) < arm_assist_tolerance['X_TOLERANCE'])
                                
                if left_assist or right_assist:
                    arm_assistance_detected = True
    
    return {
        "reps_completed": reps_completed,
        "arm_assistance_detected": arm_assistance_detected,
    }

def calculate_sway_metrics(sway_path: list, frame_rate: float = 30.0):
    """
    Calculates sway path metrics from a list of hip positions.
    """
    if not sway_path or len(sway_path) <= 2:
        return {'rms_disp': 0, 'sway_area': 0, 'mean_vel': 0}
    
    sway_path_np = np.array(sway_path)
    mean_pos = np.mean(sway_path_np, axis=0)
    rms_disp = np.sqrt(np.mean(np.sum((sway_path_np - mean_pos)**2, axis=1)))
    
    try:
        hull = ConvexHull(sway_path_np[:, :2])
        sway_area = hull.area
    except:
        sway_area = 0
    
    path_length = np.sum(np.linalg.norm(np.diff(sway_path_np, axis=0), axis=1))
    duration = len(sway_path) / frame_rate if frame_rate > 0 else 1
    mean_vel = path_length / duration if duration > 0 else 0
    
    return {'rms_disp': rms_disp, 'sway_area': sway_area, 'mean_vel': mean_vel}


# --- Pydantic Models for Test Endpoints ---
class PhysicalTestRequest(BaseModel):
    landmarks: List[LandmarkData]

class ChairStandRequest(PhysicalTestRequest):
    sit_threshold: float = 0.70
    stand_threshold: float = 0.50
    arm_assist_tolerance: dict = Field(default_factory=lambda: {
        "X_TOLERANCE": 0.05,
        "Y_BELOW_HIP": 0.08
    })


# --- Endpoints for Physical Performance Tests ---
@app.post("/run_tug_test")
def run_tug_test_endpoint(request: PhysicalTestRequest):
    """
    Runs the Timed Up and Go (TUG) test based on a sequence of pose landmarks.
    """
    try:
        sitting_threshold = 0.15 
        results = calculate_tug_stages(request.landmarks, sitting_threshold)
        return results
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during the TUG test: {str(e)}")


@app.post("/run_chair_stand_test")
def run_chair_stand_test_endpoint(request: ChairStandRequest):
    """
    Runs the Chair Stand test based on a sequence of pose landmarks.
    """
    try:
        results = run_chair_stand_test(
            request.landmarks,
            request.sit_threshold,
            request.stand_threshold,
            request.arm_assist_tolerance
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during the Chair Stand test: {str(e)}")
        
@app.post("/run_mctisb_test")
def run_mctisb_test_endpoint(request: PhysicalTestRequest):
    """
    Calculates sway metrics for the Modified Clinical Test for Sensory Interaction on Balance (mCTISB).
    """
    try:
        sway_path = [
            [(l.LEFT_HIP.x + l.RIGHT_HIP.x) / 2, (l.LEFT_HIP.y + l.RIGHT_HIP.y) / 2] 
            for l in request.landmarks 
            if l.LEFT_HIP and l.RIGHT_HIP and l.LEFT_HIP.visibility > CONFIDENCE_THRESHOLD and l.RIGHT_HIP.visibility > CONFIDENCE_THRESHOLD
        ]
        
        sway_metrics = calculate_sway_metrics(sway_path)
        
        return {
            "sway_metrics": sway_metrics,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during the mCTISB test: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # This block is for running the server locally.
    print("API is ready. Run 'uvicorn your_file_name:app --reload' to start the server.")