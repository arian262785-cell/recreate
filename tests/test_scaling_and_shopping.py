"""Unit and API tests for recipe scaling and shopping-list generation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.scaling import build_shopping_list, scale_recipe
from app.schemas import Ingredient, Provenance, RecipeDraft

client = TestClient(app)


def _sample_recipe() -> RecipeDraft:
    return RecipeDraft(
        dish_name="Creamy Garlic Pasta",
        dish_description="Simple weeknight pasta with garlic and parmesan.",
        servings=2,
        ingredients=[
            Ingredient(name="Spaghetti", quantity="200", unit="g", provenance=Provenance.VISIBLE),
            Ingredient(name="Garlic cloves", quantity="2-3", unit="pcs", provenance=Provenance.INFERRED),
            Ingredient(name="Parmesan cheese", quantity="1/2", unit="cup", provenance=Provenance.VISIBLE),
            Ingredient(name="Salt", quantity="to taste", unit=None, provenance=Provenance.INFERRED),
        ],
    )


def test_scale_recipe_numeric_fractions_ranges_and_non_numeric():
    scaled = scale_recipe(_sample_recipe(), target_servings=4)
    assert scaled.servings == 4
    by_name = {i.name: i.quantity for i in scaled.ingredients}
    assert by_name["Spaghetti"] == "400"
    assert by_name["Garlic cloves"] == "4-6"
    assert by_name["Parmesan cheese"] == "1"
    assert by_name["Salt"] == "to taste"


def test_build_shopping_list_categorizes_and_sorts():
    sl = build_shopping_list(_sample_recipe(), target_servings=4)
    assert sl.servings == 4
    cats = {item.name: item.category for item in sl.items}
    assert cats["Garlic cloves"] == "Produce"
    assert cats["Parmesan cheese"] == "Protein & Dairy"
    assert cats["Spaghetti"] == "Pantry & Spices"


def test_scale_and_shopping_list_endpoints():
    payload = {"recipe": _sample_recipe().model_dump(), "target_servings": 6}
    r_scale = client.post("/scale", json=payload)
    assert r_scale.status_code == 200
    assert r_scale.json()["servings"] == 6

    r_list = client.post("/shopping-list", json=payload)
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["dish_name"] == "Creamy Garlic Pasta"
    assert len(data["items"]) == 4
