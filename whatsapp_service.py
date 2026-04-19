from fastapi import APIRouter, HTTPException
from typing import List
from app.models.schemas import EmergencyRequest, AlertLog
from app.services.whatsapp_service import send_whatsapp_alert
from app.services.donor_ai_service import rank_donors_ai
from app.services.maps_service import calculate_distance
from app.config.database import get_database
from datetime import datetime
import uuid

router = APIRouter()


@router.post("/send-emergency")
async def send_emergency_alerts(request: EmergencyRequest):
    """
    Full emergency pipeline:
    1. Find compatible donors
    2. AI rank them by response probability
    3. Send WhatsApp alerts to top N donors
    4. Log results
    """
    db = get_database()
    request_id = str(uuid.uuid4())[:8].upper()

    # Compatibility map
    compatibility = {
        "O-":  ["O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"],
        "O+":  ["O+", "A+", "B+", "AB+"],
        "A-":  ["A-", "A+", "AB-", "AB+"],
        "A+":  ["A+", "AB+"],
        "B-":  ["B-", "B+", "AB-", "AB+"],
        "B+":  ["B+", "AB+"],
        "AB-": ["AB-", "AB+"],
        "AB+": ["AB+"],
    }

    eligible_types = [bg for bg, recipients in compatibility.items() 
                      if request.blood_group in recipients]

    donors = await db.donors.find({
        "blood_group": {"$in": eligible_types},
        "is_eligible": True
    }).to_list(500)

    if not donors:
        raise HTTPException(status_code=404, detail="No eligible donors found")

    for d in donors:
        d["id"] = str(d.pop("_id"))
        d["distance_km"] = calculate_distance(
            request.hospital_latitude, request.hospital_longitude,
            d.get("latitude", 0), d.get("longitude", 0)
        )

    ranked = rank_donors_ai(donors, request)
    top_donors = ranked[:5]  # Alert top 5

    results = []
    for donor in top_donors:
        message = _build_whatsapp_message(donor, request, request_id)
        send_result = await send_whatsapp_alert(donor["phone"], message)

        log = {
            "request_id": request_id,
            "donor_id": donor["id"],
            "donor_name": donor["name"],
            "donor_phone": donor["phone"],
            "blood_group": request.blood_group,
            "message_sent": message,
            "status": send_result["status"],
            "twilio_sid": send_result.get("sid"),
            "ai_score": donor.get("ai_score"),
            "timestamp": datetime.utcnow()
        }
        await db.alert_logs.insert_one(log)
        results.append({
            "donor_name": donor["name"],
            "phone": donor["phone"],
            "blood_group": donor["blood_group"],
            "ai_score": donor.get("ai_score"),
            "distance_km": donor.get("distance_km"),
            "status": send_result["status"]
        })

    return {
        "request_id": request_id,
        "alerts_sent": len(results),
        "blood_group": request.blood_group,
        "hospital": request.hospital_name,
        "results": results,
        "timestamp": datetime.utcnow()
    }


@router.get("/logs")
async def get_alert_logs(limit: int = 50):
    db = get_database()
    logs = await db.alert_logs.find({}).sort("timestamp", -1).limit(limit).to_list(limit)
    for log in logs:
        log["id"] = str(log.pop("_id"))
        log.pop("message_sent", None)  # omit long message body from list view
    return logs


@router.get("/logs/{request_id}")
async def get_alert_by_request(request_id: str):
    db = get_database()
    logs = await db.alert_logs.find({"request_id": request_id}).to_list(20)
    for log in logs:
        log["id"] = str(log.pop("_id"))
    return logs


def _build_whatsapp_message(donor: dict, request: EmergencyRequest, req_id: str) -> str:
    urgency_emoji = {"critical": "🚨🚨", "high": "🚨", "medium": "⚠️", "low": "ℹ️"}
    emoji = urgency_emoji.get(request.urgency_level, "🚨")

    return (
        f"{emoji} *BLOOD DONATION EMERGENCY* {emoji}\n\n"
        f"Request ID: *{req_id}*\n"
        f"Blood Group Needed: *{request.blood_group}*\n"
        f"Units Required: *{request.units_needed}*\n"
        f"Hospital: *{request.hospital_name}*\n"
        f"Urgency: *{request.urgency_level.upper()}*\n"
        f"Distance from you: *{donor.get('distance_km', 'N/A')} km*\n\n"
        f"📞 Hospital Contact: {request.contact_number}\n\n"
        f"Reply *YES* to confirm donation or *NO* to decline.\n"
        f"Your AI match score: {donor.get('ai_score', 'N/A')}/100\n\n"
        f"_Powered by Blood Bank AI System_"
    )
