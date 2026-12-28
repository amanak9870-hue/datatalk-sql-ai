import os
import io
import json
import sqlite3
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="DataTalk AI — Natural Language to SQL & Charts")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

conn = sqlite3.connect(":memory:", check_same_thread=False)
current_schema = ""
table_name = "sales_data"

class QueryRequest(BaseModel):
    question: str

def load_dataframe_to_db(df: pd.DataFrame):
    global current_schema
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    cols = ", ".join([f"{col} ({dtype})" for col, dtype in zip(df.columns, df.dtypes)])
    current_schema = f"Table: {table_name} | Columns: {cols}"

sample_df = pd.DataFrame()
sample_df["Product"] = ["Laptop", "Smartphone", "Tablet", "Headphones", "Smartwatch", "Monitor"]
sample_df["Category"] = ["Electronics", "Electronics", "Electronics", "Accessories", "Wearables", "Electronics"]
sample_df["Sales"] = [1500, 800, 600, 200, 300, 400]
sample_df["Units_Sold"] = [17, 60, 18, 125, 38, 26]
load_dataframe_to_db(sample_df)

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("../index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/schema")
async def get_schema():
    df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 10", conn)
    return {
        "schema": current_schema,
        "preview": df.to_dict(orient="records")
    }

@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file")
    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    load_dataframe_to_db(df)
    return {"message": f"Uploaded {file.filename} ({len(df)} rows)", "schema": current_schema}

@app.post("/api/ask")
async def ask_data(req: QueryRequest):
    prompt = f"""You are an expert SQL & Data Visualization assistant.
Database Schema:
{current_schema}

User Question: "{req.question}"

Return ONLY a valid JSON object (no markdown, no backticks) with these exact keys:
1. "sql": A valid SQLite SELECT query to answer the question.
2. "explanation": A brief 1-sentence explanation of the result.
3. "chart_type": Choose "bar", "pie", or "line" based on the data.
4. "x_key": Column name from the SQL result for X-axis labels.
5. "y_key": Numeric column name from the SQL result for Y-axis values.
"""
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        raw_text = response.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        ai_plan = json.loads(raw_text)

        result_df = pd.read_sql_query(ai_plan["sql"], conn)
        return {
            "sql": ai_plan["sql"],
            "explanation": ai_plan["explanation"],
            "chart_type": ai_plan.get("chart_type", "bar"),
            "x_key": ai_plan.get("x_key"),
            "y_key": ai_plan.get("y_key"),
            "data": result_df.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
