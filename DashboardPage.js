from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class BloodGroup(str, Enum):
    A_POS = "A+"
    A_NEG = "A-"
    B_POS = "B+"
    B_NEG = "B-"
    AB_POS = "AB+"
    AB_NEG = "AB-"
    O_POS = "O+"
    O_NEG = "O-"


class StockStatus(str, Enum):
    CRITICAL = "critical"
    LOW = "low"
    ADEQUATE = "adequate"
    HIGH = "high"


class BloodInventory(BaseModel):
    blood_group: BloodGroup
    units_available: int
    units_reserved: int = 0
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    hospital_id: str
    expiry_dates: List[datetime] = []

    @property
    def status(self) -> StockStatus:
        if self.units_available <= 5:
            return StockStatus.CRITICAL
        elif self.units_available <= 15:
            return StockStatus.LOW
        elif self.units_available <= 50:
            return StockStatus.ADEQUATE
        return StockStatus.HIGH


class BloodInventoryResponse(BloodInventory):
    id: str
    status: str


class DonorProfile(BaseModel):
    name: str
    phone: str
    blood_group: BloodGroup
    age: int
    weight_kg: float
    last_donation_date: Optional[datetime] = None
    total_donations: int = 0
    latitude: float
    longitude: float
    is_eligible: bool = True
    response_rate: float = 0.75  # historical accept rate (0-1)
    avg_response_minutes: float = 15.0
    health_conditions: List[str] = []


class DonorResponse(DonorProfile):
    id: str
    ai_score: Optional[float] = None
    estimated_response_minutes: Optional[float] = None
    distance_km: Optional[float] = None


class EmergencyRequest(BaseModel):
    blood_group: BloodGroup
    units_needed: int
    hospital_name: str
    hospital_latitude: float
    hospital_longitude: float
    urgency_level: str = "high"  # low | medium | high | critical
    contact_number: str
    notes: Optional[str] = None


class AlertLog(BaseModel):
    request_id: str
    donor_id: str
    donor_phone: str
    message_sent: str
    status: str  # sent | delivered | failed
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    twilio_sid: Optional[str] = None


class PredictionRequest(BaseModel):
    blood_group: BloodGroup
    days_ahead: int = 7
    hospital_id: Optional[str] = None


class PredictionResult(BaseModel):
    blood_group: BloodGroup
    predictions: List[dict]  # [{date, predicted_units, confidence}]
    shortage_risk: str  # low | medium | high | critical
    recommended_action: str
    model_used: str
