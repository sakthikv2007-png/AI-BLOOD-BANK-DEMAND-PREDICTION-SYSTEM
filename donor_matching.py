from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import blood_inventory, donor_matching, alerts, predictions, hospital_network
from app.config.database import connect_db, disconnect_db

app = FastAPI(
    title="Blood Bank AI System",
    description="AI-Powered Blood Bank Demand Forecasting & Emergency Donor Matching",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    await connect_db()

@app.on_event("shutdown")
async def shutdown():
    await disconnect_db()

app.include_router(blood_inventory.router, prefix="/api/inventory", tags=["Inventory"])
app.include_router(donor_matching.router, prefix="/api/donors", tags=["Donors"])
app.include_router(alerts.router, prefix="/api/alerts", tags=["Alerts"])
app.include_router(predictions.router, prefix="/api/predictions", tags=["Predictions"])
app.include_router(hospital_network.router, prefix="/api/hospitals", tags=["Hospital Network"])

@app.get("/")
def root():
    return {"status": "Blood Bank AI System running"}
