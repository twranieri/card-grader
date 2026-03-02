from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import shutil
import uuid
from grading import grade_card_pair

app = FastAPI()

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/grade")
async def grade(front: UploadFile = File(...), back: UploadFile = File(...)):
    front_name = f"{uuid.uuid4()}_front.jpg"
    back_name = f"{uuid.uuid4()}_back.jpg"

    with open(front_name, "wb") as f:
        shutil.copyfileobj(front.file, f)

    with open(back_name, "wb") as f:
        shutil.copyfileobj(back.file, f)

    result = grade_card_pair(front_name, back_name)

    return result