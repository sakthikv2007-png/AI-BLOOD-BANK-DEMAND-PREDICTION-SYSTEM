from fastapi import APIRouter, HTTPException, Depends
from typing import List, Optional
from datetime import datetime
from app.models.schemas import BloodInventory, BloodGroup
from app.config.database import get_database

router = APIRouter()


@router.get("/", response_model=List[dict])
async def get_all_inventory():
    db = get_database()
    inventory = await db.blood_inventory.find({}).to_list(100)
    for item in inventory:
        item["id"] = str(item.pop("_id"))
        units = item.get("units_available", 0)
        if units <= 5:
            item["status"] = "critical"
        elif units <= 15:
            item["status"] = "low"
        elif units <= 50:
            item["status"] = "adequate"
        else:
            item["status"] = "high"
    return inventory


@router.get("/{blood_group}", response_model=dict)
async def get_inventory_by_group(blood_group: str):
    db = get_database()
    item = await db.blood_inventory.find_one({"blood_group": blood_group})
    if not item:
        raise HTTPException(status_code=404, detail="Blood group not found")
    item["id"] = str(item.pop("_id"))
    return item


@router.post("/update")
async def update_inventory(data: BloodInventory):
    db = get_database()
    result = await db.blood_inventory.update_one(
        {"blood_group": data.blood_group, "hospital_id": data.hospital_id},
        {"$set": {**data.dict(), "last_updated": datetime.utcnow()}},
        upsert=True
    )
    return {"updated": result.modified_count, "upserted": result.upserted_id is not None}


@router.get("/summary/all-groups")
async def inventory_summary():
    db = get_database()
    inventory = await db.blood_inventory.find({}).to_list(100)
    summary = {}
    for item in inventory:
        bg = item["blood_group"]
        units = item.get("units_available", 0)
        if units <= 5:
            status = "critical"
        elif units <= 15:
            status = "low"
        elif units <= 50:
            status = "adequate"
        else:
            status = "high"
        summary[bg] = {
            "units": units,
            "status": status,
            "last_updated": item.get("last_updated")
        }
    return summary


@router.post("/seed-demo-data")
async def seed_demo_data():
    """Seed demo inventory data for testing."""
    db = get_database()
    demo = [
        {"blood_group": "A+", "units_available": 45, "units_reserved": 5, "hospital_id": "H001"},
        {"blood_group": "A-", "units_available": 12, "units_reserved": 2, "hospital_id": "H001"},
        {"blood_group": "B+", "units_available": 60, "units_reserved": 10, "hospital_id": "H001"},
        {"blood_group": "B-", "units_available": 8,  "units_reserved": 1, "hospital_id": "H001"},
        {"blood_group": "AB+","units_available": 30, "units_reserved": 3, "hospital_id": "H001"},
        {"blood_group": "AB-","units_available": 4,  "units_reserved": 0, "hospital_id": "H001"},
        {"blood_group": "O+", "units_available": 55, "units_reserved": 8, "hospital_id": "H001"},
        {"blood_group": "O-", "units_available": 3,  "units_reserved": 2, "hospital_id": "H001"},
    ]
    for item in demo:
        item["last_updated"] = datetime.utcnow()
        await db.blood_inventory.update_one(
            {"blood_group": item["blood_group"], "hospital_id": item["hospital_id"]},
            {"$set": item},
            upsert=True
        )
    return {"seeded": len(demo), "message": "Demo inventory data seeded successfully"}
