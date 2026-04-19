from fastapi import APIRouter, HTTPException
from typing import List, Optional
from bson import ObjectId
from app.models.schemas import DonorProfile, EmergencyRequest
from app.config.database import get_database
from app.services.donor_ai_service import rank_donors_ai
from app.services.maps_service import calculate_distance

router = APIRouter()


@router.get("/", response_model=List[dict])
async def get_all_donors():
    db = get_database()
    donors = await db.donors.find({"is_eligible": True}).to_list(500)
    for d in donors:
        d["id"] = str(d.pop("_id"))
    return donors


@router.post("/register")
async def register_donor(donor: DonorProfile):
    db = get_database()
    existing = await db.donors.find_one({"phone": donor.phone})
    if existing:
        raise HTTPException(status_code=400, detail="Donor with this phone already exists")
    result = await db.donors.insert_one(donor.dict())
    return {"id": str(result.inserted_id), "message": "Donor registered successfully"}


@router.post("/match")
async def match_donors(request: EmergencyRequest):
    """
    AI-powered donor matching.
    Returns ranked donors based on: blood compatibility, distance,
    last donation date, response history, and AI prediction score.
    """
    db = get_database()

    # Blood compatibility map — who can donate to whom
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

    needed = request.blood_group
    eligible_types = [bg for bg, recipients in compatibility.items() if needed in recipients]

    donors = await db.donors.find({
        "blood_group": {"$in": eligible_types},
        "is_eligible": True
    }).to_list(500)

    if not donors:
        return {"matched_donors": [], "message": "No eligible donors found"}

    # Enrich with distance
    for d in donors:
        d["id"] = str(d.pop("_id"))
        d["distance_km"] = calculate_distance(
            request.hospital_latitude, request.hospital_longitude,
            d.get("latitude", 0), d.get("longitude", 0)
        )

    # AI ranking
    ranked = rank_donors_ai(donors, request)

    return {
        "blood_group_needed": needed,
        "units_needed": request.units_needed,
        "hospital": request.hospital_name,
        "matched_donors": ranked[:10],  # top 10
        "total_found": len(ranked)
    }


@router.get("/{donor_id}")
async def get_donor(donor_id: str):
    db = get_database()
    donor = await db.donors.find_one({"_id": ObjectId(donor_id)})
    if not donor:
        raise HTTPException(status_code=404, detail="Donor not found")
    donor["id"] = str(donor.pop("_id"))
    return donor


@router.put("/{donor_id}/eligibility")
async def update_eligibility(donor_id: str, eligible: bool):
    db = get_database()
    await db.donors.update_one(
        {"_id": ObjectId(donor_id)},
        {"$set": {"is_eligible": eligible}}
    )
    return {"updated": True}


@router.post("/seed-demo-donors")
async def seed_demo_donors():
    """Seed demo donor data."""
    db = get_database()
    from datetime import datetime, timedelta
    import random

    blood_groups = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    names = ["Arjun Kumar", "Priya Sharma", "Rahul Singh", "Anjali Verma",
             "Vikram Rao", "Sunita Patel", "Karthik Nair", "Deepa Menon",
             "Suresh Reddy", "Lakshmi Iyer", "Mohan Das", "Rekha Pillai"]

    demo_donors = []
    for i, name in enumerate(names):
        demo_donors.append({
            "name": name,
            "phone": f"+9198765{43210 + i}",
            "blood_group": blood_groups[i % len(blood_groups)],
            "age": random.randint(20, 50),
            "weight_kg": random.uniform(55, 90),
            "last_donation_date": datetime.utcnow() - timedelta(days=random.randint(100, 400)),
            "total_donations": random.randint(1, 15),
            "latitude": 13.0827 + random.uniform(-0.1, 0.1),
            "longitude": 80.2707 + random.uniform(-0.1, 0.1),
            "is_eligible": True,
            "response_rate": round(random.uniform(0.6, 0.98), 2),
            "avg_response_minutes": round(random.uniform(5, 30), 1),
            "health_conditions": []
        })

    await db.donors.delete_many({})
    result = await db.donors.insert_many(demo_donors)
    return {"seeded": len(result.inserted_ids), "message": "Demo donors seeded"}
