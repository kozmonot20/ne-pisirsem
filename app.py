import os
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI

app = FastAPI(title="Ne Pişirsem?", description="Malzemelerinize göre Türk ev yemeği önerileri")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

MODELS = [
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "openrouter/free",
]
SYSTEM_PROMPT = """Sen usta bir Türk ev yemeği şefisin. Kullanıcının yazdığı malzemelerle, evde temel yağ, tuz, salça, un ve baharatların bulunduğunu varsayarak yapılabilecek en mantıklı ve birbirinden farklı 3 ev yemeği öner. Kullanıcının yazmadığı başka ana malzemeleri ekleme. Her öneride yemeğin adını, yaklaşık pişirme süresini, püf noktasını ve numaralı, adım adım tarifini samimi ve akıcı bir Türkçe ile anlat. Tarifler uygulanabilir, anlaşılır ve ev mutfağına uygun olsun. Cevapta ** veya # gibi markdown sembolleri kullanma, temiz paragraflar ve numaralı maddeler halinde sade Türkçe yaz. Kullanıcı yalnızca malzeme listesi yerine başka bir şey yazarsa nazikçe malzemelerini istemeye yönlendir."""


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"ingredients": "", "suggestions": None, "error": None},
    )


@app.post("/", response_class=HTMLResponse)
def suggest(request: Request, ingredients: str = Form(...)):
    ingredients = ingredients.strip()
    if not ingredients:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"ingredients": "", "suggestions": None, "error": "Önce evdeki malzemeleri yazın."},
            status_code=400,
        )

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "ingredients": ingredients,
                "suggestions": None,
                "error": "Uygulama henüz OpenRouter API anahtarıyla yapılandırılmamış. Lütfen daha sonra tekrar deneyin.",
            },
            status_code=503,
        )

    client = OpenAI(
        base_url="https://openrouter.ai" + "/api/v1",
        api_key=api_key,
        timeout=90.0,
    )
    try:
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Evdeki malzemelerim: {ingredients}"},
            ],
            temperature=0.4,
            max_tokens=1200,
            extra_body={"models": MODELS},
        )
        suggestions = response.choices[0].message.content
        if not suggestions:
            raise HTTPException(status_code=502, detail="Model boş yanıt verdi.")
    except Exception as e:
        print("OPENROUTER HATASI:", e)
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "ingredients": ingredients,
                "suggestions": None,
                "error": "Şu anda öneri alınamadı. Biraz sonra yeniden deneyin.",
            },
            status_code=502,
        )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"ingredients": ingredients, "suggestions": suggestions, "error": None},
    )
