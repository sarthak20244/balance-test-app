from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict

app = FastAPI()

# Allow frontend to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or "http://localhost:5500" for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Landmark(BaseModel):
    timestamp: float
    LEFT_HIP: Dict
    RIGHT_HIP: Dict
    LEFT_WRIST: Dict = None
    RIGHT_WRIST: Dict = None

@app.post("/run_mctisb_test")
def run_mctisb(landmarks: List[Landmark]):
    return {"sway_metrics":{"sway_area":1.0,"rms_disp":0.5,"mean_vel":0.2},"message":"mCTISB metrics calculated"}

@app.post("/run_tug_test")
def run_tug(landmarks: List[Landmark]):
    return {"stand_time":1.2,"total_time":8.5,"message":"TUG test completed"}

@app.post("/run_chair_stand_test")
def run_chair(landmarks: List[Landmark]):
    return {"repetitions":5,"assisted_repetitions":1,"message":"Chair Stand test completed"}
