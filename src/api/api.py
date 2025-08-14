# routes/faces.py
from fastapi import APIRouter, Query
from typing import Dict, List
from pydantic import BaseModel
from repo.detector import FaceDetector
from repo.recognizer import FaceMapper
import base64
from pathlib import Path
import cv2

router = APIRouter()

# Initialize models
detector = FaceDetector(model_path="yolov8n.pt")
face_mapper = FaceMapper(model_name="Facenet", similarity_threshold=0.3)

# In-memory storage
face_mappings: Dict[str, List[str]] = {}
name_mappings: Dict[str, str] = {}

class NameAssignment(BaseModel):
    names: Dict[str, str]

@router.get("/process_folder/")
def process_folder(folder_path: str, confidence: float = Query(0.8, ge=0.0, le=1.0)):
    """Detect unique faces from folder."""
    global face_mappings, name_mappings
    detection_results = detector.detect_faces_in_folder(folder_path)
    face_mappings = face_mapper.map_faces(detection_results)
    name_mappings = {}
    return {"message": "Processing completed", "unique_faces": list(face_mappings.keys())}

@router.post("/assign_names/")
def assign_names(assignments: NameAssignment):
    """Assign names to face IDs."""
    global name_mappings
    name_mappings.update(assignments.names)
    return {"message": "Names assigned successfully", "assigned_names": name_mappings}

@router.get("/search_by_name/")
def search_by_name(name: str):
    """Return image previews for a given name."""
    matched_ids = [fid for fid, pname in name_mappings.items() if pname.lower() == name.lower()]
    if not matched_ids:
        return {"message": "No match found"}
    
    image_paths = []
    for fid in matched_ids:
        image_paths.extend(face_mappings.get(fid, []))
    
    previews = []
    for img_path in set(image_paths):
        if Path(img_path).is_file():
            img = cv2.imread(str(img_path))
            if img is not None:
                _, buffer = cv2.imencode('.jpg', img)
                previews.append({
                    "path": str(img_path),
                    "preview_base64": base64.b64encode(buffer).decode("utf-8")
                })
    
    return {"name": name, "images": previews}