"""
Hospital Network: Find nearby hospitals with required blood + expiry tracking.
"""
from fastapi import APIRouter, HTTPException
from typing import List, Optional
from datetime import datetime, timedelta
from app.config.database import get_database
from app.services.maps_service import calculate_distance, get_maps_url

router = APIRouter()


@router.get("/nearby")
async def find_nearby_hospitals(
    blood_group: str,
    units_needed: int = 1,
    lat: float = 13.0827,
    lon: float = 80.2707,
    radius_km: float = 50.0
):
    """
    Find nearby hospitals that have the required blood group in stock.
    Returns hospitals sorted by distance with real-time availability.
    """
    db = get_database()

    # Get all hospitals with this blood group in stock
    hospitals = await db.hospital_inventory.find({
        "blood_group": blood_group,
        "units_available": {"$gte": units_needed}
    }).to_list(200)

    if not hospitals:
        return {
            "blood_group": blood_group,
            "units_needed": units_needed,
            "nearby_hospitals": [],
            "message": "No hospitals found with required blood. Try expanding radius or checking compatibility."
        }

    results = []
    for h in hospitals:
        h_lat = h.get("latitude", 0)
        h_lon = h.get("longitude", 0)
        dist = calculate_distance(lat, lon, h_lat, h_lon)

        if dist <= radius_km:
            # Check expiry of available units
            expiry_info = _analyze_expiry(h.get("blood_units", []))

            results.append({
                "hospital_id": h.get("hospital_id"),
                "hospital_name": h.get("hospital_name", "Unknown Hospital"),
                "address": h.get("address", ""),
                "phone": h.get("phone", ""),
                "blood_group": blood_group,
                "units_available": h.get("units_available", 0),
                "units_expiring_soon": expiry_info["expiring_within_7_days"],
                "units_expired": expiry_info["already_expired"],
                "nearest_expiry": expiry_info["nearest_expiry"],
                "distance_km": dist,
                "maps_url": get_maps_url(h_lat, h_lon, lat, lon),
                "last_updated": h.get("last_updated"),
                "is_24h": h.get("is_24h", False),
            })

    # Sort by distance
    results.sort(key=lambda x: x["distance_km"])

    return {
        "blood_group": blood_group,
        "units_needed": units_needed,
        "search_radius_km": radius_km,
        "your_location": {"lat": lat, "lon": lon},
        "nearby_hospitals": results[:15],
        "total_found": len(results)
    }


@router.get("/expiry-dashboard")
async def get_expiry_dashboard(hospital_id: Optional[str] = None):
    """
    Full expiry dashboard: shows all blood units with expiry dates,
    color-coded by urgency (expired / expiring soon / safe).
    """
    db = get_database()
    query = {}
    if hospital_id:
        query["hospital_id"] = hospital_id

    records = await db.hospital_inventory.find(query).to_list(500)

    now = datetime.utcnow()
    critical = []   # expired or expiring within 24h
    warning = []    # expiring within 7 days
    safe = []       # more than 7 days

    for rec in records:
        for unit in rec.get("blood_units", []):
            expiry = unit.get("expiry_date")
            if not expiry:
                continue
            if isinstance(expiry, str):
                expiry = datetime.fromisoformat(expiry)

            days_left = (expiry - now).days
            entry = {
                "hospital_name": rec.get("hospital_name"),
                "hospital_id": rec.get("hospital_id"),
                "blood_group": rec.get("blood_group"),
                "unit_id": unit.get("unit_id"),
                "donor_id": unit.get("donor_id"),
                "collection_date": unit.get("collection_date"),
                "expiry_date": expiry,
                "days_until_expiry": days_left,
                "status": "expired" if days_left < 0 else ("critical" if days_left <= 1 else ("warning" if days_left <= 7 else "safe"))
            }

            if days_left < 0 or days_left <= 1:
                critical.append(entry)
            elif days_left <= 7:
                warning.append(entry)
            else:
                safe.append(entry)

    return {
        "generated_at": now,
        "summary": {
            "total_units_tracked": len(critical) + len(warning) + len(safe),
            "expired_or_critical": len(critical),
            "expiring_within_7_days": len(warning),
            "safe": len(safe)
        },
        "critical": sorted(critical, key=lambda x: x["days_until_expiry"]),
        "warning": sorted(warning, key=lambda x: x["days_until_expiry"]),
        "safe": sorted(safe, key=lambda x: x["days_until_expiry"])
    }


@router.post("/seed-hospital-network")
async def seed_hospital_network():
    """Seed realistic multi-hospital network data with blood units + expiry dates."""
    db = get_database()
    now = datetime.utcnow()

    hospitals = [
        {"hospital_id": "H001", "hospital_name": "Apollo Hospital Chennai", "address": "21 Greams Lane, Chennai", "phone": "+914428290200", "latitude": 13.0604, "longitude": 80.2496, "is_24h": True},
        {"hospital_id": "H002", "hospital_name": "Fortis Malar Hospital", "address": "52 1st Main Rd, Adyar, Chennai", "phone": "+914424540000", "latitude": 13.0012, "longitude": 80.2565, "is_24h": True},
        {"hospital_id": "H003", "hospital_name": "MIOT International", "address": "4/112 Mount Poonamallee Rd", "phone": "+914422490000", "latitude": 13.0454, "longitude": 80.1683, "is_24h": True},
        {"hospital_id": "H004", "hospital_name": "Kauvery Hospital", "address": "199 Luz Church Rd, Mylapore", "phone": "+914428112233", "latitude": 13.0343, "longitude": 80.2675, "is_24h": False},
        {"hospital_id": "H005", "hospital_name": "Sri Ramachandra Hospital", "address": "No. 1, Ramachandra Nagar, Porur", "phone": "+914445928888", "latitude": 13.0358, "longitude": 80.1596, "is_24h": True},
    ]

    blood_groups = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    import random

    await db.hospital_inventory.delete_many({})
    inserted = 0

    for hosp in hospitals:
        for bg in blood_groups:
            # Generate individual blood units with unique expiry dates
            num_units = random.randint(2, 20)
            units = []
            for i in range(num_units):
                # Mix of nearly-expired, soon-to-expire, and fresh units
                days_offset = random.choice([-1, 0, 2, 3, 5, 7, 10, 14, 20, 25, 30, 35, 40, 42])
                units.append({
                    "unit_id": f"{hosp['hospital_id']}-{bg}-{i+1:03d}",
                    "donor_id": f"DONOR-{random.randint(1000,9999)}",
                    "collection_date": now - timedelta(days=42 - days_offset),
                    "expiry_date": now + timedelta(days=days_offset)
                })

            # Only count non-expired
            available = sum(1 for u in units if (u["expiry_date"] - now).days >= 0)

            doc = {
                **hosp,
                "blood_group": bg,
                "units_available": available,
                "blood_units": units,
                "last_updated": now
            }
            await db.hospital_inventory.insert_one(doc)
            inserted += 1

    return {"message": f"Seeded {len(hospitals)} hospitals × {len(blood_groups)} blood groups = {inserted} records"}


# ── helpers ────────────────────────────────────────────────────────────────────

def _analyze_expiry(units: list) -> dict:
    now = datetime.utcnow()
    expiring_soon = 0
    expired = 0
    nearest = None

    for unit in units:
        exp = unit.get("expiry_date")
        if not exp:
            continue
        if isinstance(exp, str):
            exp = datetime.fromisoformat(exp)
        days_left = (exp - now).days
        if days_left < 0:
            expired += 1
        elif days_left <= 7:
            expiring_soon += 1
        if nearest is None or exp < nearest:
            nearest = exp

    return {
        "expiring_within_7_days": expiring_soon,
        "already_expired": expired,
        "nearest_expiry": nearest
    }
