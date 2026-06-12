"""
Cuadro oficial de eliminatorias del Mundial 2026 (32 equipos).

Codifica la estructura oficial publicada por FIFA:
  - Ronda de 32 (partidos 73-88): emparejamientos por posición de grupo.
  - Asignación de los 8 mejores terceros a sus 8 slots, respetando los conjuntos de
    grupos elegibles de cada slot (Annex C de FIFA). La asignación exacta de Annex C
    depende de las 495 combinaciones; aquí se resuelve con un emparejamiento bipartito
    válido que respeta la elegibilidad publicada (fiel a las restricciones oficiales).
  - Árbol del cuadro (R16 89-96, QF 97-100, SF 101-102, Final 104).

Especificación de cada plaza:
  ("W", "A")  -> ganador del grupo A
  ("R", "A")  -> segundo del grupo A
  ("3", {grupos})  -> mejor tercero proveniente de uno de esos grupos
"""
from __future__ import annotations

# Ronda de 32: (nº partido, plaza_local, plaza_visita)
R32 = [
    (73, ("R", "A"), ("R", "B")),
    (74, ("W", "E"), ("3", frozenset("ABCDF"))),
    (75, ("W", "F"), ("R", "C")),
    (76, ("W", "C"), ("R", "F")),
    (77, ("W", "I"), ("3", frozenset("CDFGH"))),
    (78, ("R", "E"), ("R", "I")),
    (79, ("W", "A"), ("3", frozenset("CEFHI"))),
    (80, ("W", "L"), ("3", frozenset("EHIJK"))),
    (81, ("W", "D"), ("3", frozenset("BEFIJ"))),
    (82, ("W", "G"), ("3", frozenset("AEHIJ"))),
    (83, ("R", "K"), ("R", "L")),
    (84, ("W", "H"), ("R", "J")),
    (85, ("W", "B"), ("3", frozenset("EFGIJ"))),
    (86, ("W", "J"), ("R", "H")),
    (87, ("W", "K"), ("3", frozenset("DEIJL"))),
    (88, ("R", "D"), ("R", "G")),
]

# Árbol: nº partido -> (nº partido cuyo ganador es local, nº cuyo ganador es visita)
TREE = {
    89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
    97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96),
    101: (97, 98), 102: (99, 100),
    104: (101, 102),
}
# Etiqueta de la ronda que ALCANZA el ganador de cada partido.
# Ganar en R32 (73-88) -> llega a octavos (R16); ganar 89-96 -> cuartos (QF); etc.
ROUND_REACHED = {
    **{m: "R16" for m in range(73, 89)},
    **{m: "QF" for m in range(89, 97)},
    **{m: "SF" for m in range(97, 101)},
    **{m: "Final" for m in (101, 102)},
    104: "Champion",
}


def assign_thirds(third_groups: list[str]) -> dict[int, str]:
    """
    Empareja los grupos de los 8 terceros clasificados con sus 8 slots respetando la
    elegibilidad. third_groups: lista de letras de grupo (una por tercero clasificado).
    Devuelve {nº_partido_slot: letra_grupo}. Usa emparejamiento bipartito (Hungarian
    por aumento de caminos) para garantizar una asignación válida si existe.
    """
    slots = [(m, spec[1]) for m, _, spec in R32 if spec[0] == "3"]  # [(nº, set_elegible)]
    assign: dict[int, int] = {}  # slot_idx -> group_idx (emparejamiento bipartito)

    def augment(slot_idx, visited):
        m, eligible = slots[slot_idx]
        for gi, g in enumerate(third_groups):
            if g in eligible and gi not in visited:
                visited.add(gi)
                taken_by = next((si for si, g2 in assign.items() if g2 == gi), None)
                if taken_by is None or augment(taken_by, visited):
                    assign[slot_idx] = gi
                    return True
        return False

    for si in range(len(slots)):
        augment(si, set())

    return {slots[si][0]: third_groups[gi] for si, gi in assign.items()}


if __name__ == "__main__":
    # prueba: 8 terceros de grupos A,B,C,D,E,F,G,H
    demo = list("ABCDEFGH")
    a = assign_thirds(demo)
    print("Asignación de terceros (slot -> grupo):")
    for m in sorted(a):
        print(f"  Partido {m}: tercero del grupo {a[m]}")
    print(f"Slots cubiertos: {len(a)}/8")
