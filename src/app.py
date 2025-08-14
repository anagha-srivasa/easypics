# main.py
from fastapi import FastAPI
from api import api as faces
import uvicorn

app = FastAPI()
app.include_router(faces.router, prefix="/faces", tags=["Faces API"])

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)