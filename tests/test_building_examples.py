from relife_forecasting.building_examples import BUILDING_ARCHETYPES


def test_all_archetypes_have_positive_net_floor_area():
    zero_area = [
        archetype["name"]
        for archetype in BUILDING_ARCHETYPES
        if archetype["bui"]["building"]["net_floor_area"] <= 0
    ]

    assert zero_area == []


def test_net_floor_area_is_the_conditioned_area_of_the_workbook():
    # AT_SFH_0-1945: footprint 74.9 m2 x 2 floors x 0.85 net/gross = 127.3 m2
    # (Archetypes_21_12_2026, "Conditioned floor area (building)").
    archetype = next(
        entry for entry in BUILDING_ARCHETYPES if entry["name"] == "AT_SFH_0-1945"
    )

    assert archetype["bui"]["building"]["net_floor_area"] == 127.3


def test_spec_provided_net_floor_area_is_preserved():
    # Legacy archetypes ship real areas in their specs and must pass through
    # unchanged (SFH_0_1945 declares 125.0).
    archetype = next(
        entry for entry in BUILDING_ARCHETYPES if entry["name"] == "SFH_0_1945"
    )

    assert archetype["bui"]["building"]["net_floor_area"] == 125.0


if __name__ == "__main__":
    test_all_archetypes_have_positive_net_floor_area()
    test_net_floor_area_is_the_conditioned_area_of_the_workbook()
    test_spec_provided_net_floor_area_is_preserved()
