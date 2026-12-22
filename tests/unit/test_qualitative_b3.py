import numpy as np

from scripts.qualitative_b3 import choose, grid_energy


def test_deterministic_sample_balances_groups_and_avoids_repeated_sources():
    routes = []
    contexts = {}
    for condition in "ABCD":
        for group_index, group in enumerate(("Tail", "Medium")):
            for index in range(31):
                country = group_index * 31 + index
                source = f"country-{country}/image.png"
                contexts[source] = ("built+road", "road+sky", "vegetation+sky")[index % 3]
                routes.append({"source_id": source, "class_id": country, "slot_index": "ABCD".index(condition),
                               "method": "B3", "route": "diffusion", "group": group,
                               "executed_condition": condition})
    sampled = choose(routes, contexts)
    assert sampled == choose(routes[::-1], contexts)
    assert len(sampled) == len({row["source_id"] for row in sampled}) == 40
    assert len({row["class_id"] for row in sampled}) == 40
    for code in "ABCD":
        for group in ("Tail", "Medium"):
            assert sum(r["executed_condition"] == code and r["group"] == group for r in sampled) == 5


def test_grid_energy_locates_a_seam_introduced_after_proposal():
    base = np.zeros((36, 36, 3), dtype=np.uint8)
    proposal = np.full_like(base, 80)
    final = base.copy()
    final[:, 12:] = 80
    caps = np.zeros((36, 36), dtype=np.uint8)
    caps[:, 12:] = 2
    mask = np.ones(caps.shape, dtype=bool)
    energy = grid_energy({"T": base, "proposal": proposal, "B3": final}, caps,
                         np.full(caps.shape, -1), [{"tile": [0, 0]}], [mask], 3)
    assert energy["x1"]["coordinate"] == 12
    assert energy["x1"]["edges"] == 36
    assert energy["x1"]["proposal_on"] == 0
    assert energy["x1"]["B3_on"] == 80 and energy["x1"]["B3_near"] == 0
