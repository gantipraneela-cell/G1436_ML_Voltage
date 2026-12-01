import numpy as np
import joblib

from pathlib import Path
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from matminer.featurizers.composition import ElementProperty

ROOT = Path(__file__).resolve().parent

preprocessor = joblib.load(
    ROOT / "model" / "preprocessor.pkl"
)

INPUT_FEATURES = preprocessor["input_features"]
SELECTED_FEATURES = preprocessor["selected_features"]

PROPS = [
    "Z", "X", "atomic_mass", "atomic_radius",
    "mendeleev_no", "row", "group"
]

STATS = ["mean", "min", "max", "range", "std"]

SYSTEMS = [
    "cubic", "hexagonal", "monoclinic",
    "orthorhombic", "tetragonal",
    "triclinic", "trigonal"
]

magpie = ElementProperty.from_preset("magpie")

MAGPIE_LABELS = [
    label.replace("MagpieData ", "")
    .replace(" ", "_")
    .lower()
    for label in magpie.feature_labels()
]


def number(value):

    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan

    except (TypeError, ValueError):
        return np.nan


# ==========================================
# V1: ELEMENTAL STATISTICS
# ==========================================

def elemental_stats(comp, prefix):

    fc = comp.fractional_composition
    elements = list(fc.elements)

    weights = np.array(
        [fc[e] for e in elements],
        dtype=float
    )

    result = {}

    for prop in PROPS:

        values = []

        for e in elements:

            try:
                values.append(number(getattr(e, prop)))

            except Exception:
                values.append(np.nan)

        values = np.asarray(values, dtype=float)

        valid = ~np.isnan(values)

        if not valid.any():
            continue

        v = values[valid]
        w = weights[valid]

        w = w / w.sum()

        mean = (v * w).sum()

        result[f"{prefix}{prop}_mean"] = mean
        result[f"{prefix}{prop}_min"] = v.min()
        result[f"{prefix}{prop}_max"] = v.max()
        result[f"{prefix}{prop}_range"] = v.max() - v.min()

        result[f"{prefix}{prop}_std"] = np.sqrt(
            (w * (v - mean) ** 2).sum()
        )

    return result


def extract_v1(
    formula_charge,
    formula_discharge,
    fracA_charge,
    fracA_discharge,
    host_structure
):

    cc = Composition(formula_charge)
    cd = Composition(formula_discharge)

    if not isinstance(host_structure, Structure):
        host_structure = Structure.from_dict(
            host_structure
        )

    sga = SpacegroupAnalyzer(
        host_structure,
        symprec=0.1
    )

    lattice = host_structure.lattice

    result = {
        "spacegroup": sga.get_space_group_number(),
        "fracA_charge": float(fracA_charge),
        "fracA_discharge": float(fracA_discharge),
        "nLi_charge": float(cc["Li"]),
        "nLi_discharge": float(cd["Li"]),
        "lat_a": lattice.a,
        "lat_b": lattice.b,
        "lat_c": lattice.c,
        "lat_alpha": lattice.alpha,
        "lat_beta": lattice.beta,
        "lat_gamma": lattice.gamma,
        "density": host_structure.density
    }

    crystal = sga.get_crystal_system()

    for system in SYSTEMS:

        result[f"crystal_system_{system}"] = float(
            crystal == system
        )

    result.update(elemental_stats(cc, "chg_"))
    result.update(elemental_stats(cd, "dis_"))

    for element, fraction in (
        cd.fractional_composition
        .get_el_amt_dict().items()
    ):

        result[f"frac_{element}"] = fraction

    for name in INPUT_FEATURES:

        if name.startswith("frac_"):
            result.setdefault(name, 0.0)

    return result


# ==========================================
# V3: DIFFERENCE AND GEOMETRY FEATURES
# ==========================================

def extract_v3(base):

    fc = base["fracA_charge"]
    fd = base["fracA_discharge"]

    result = {
        "delta_li_fraction": fd - fc,
        "abs_delta_li_fraction": abs(fd - fc),
        "mean_li_fraction": (fd + fc) / 2,
        "li_fraction_ratio": (
            fd / fc if fc != 0 else np.nan
        )
    }

    for prop in PROPS:

        for stat in STATS:

            c = base.get(
                f"chg_{prop}_{stat}", np.nan
            )

            d = base.get(
                f"dis_{prop}_{stat}", np.nan
            )

            result[f"delta_{prop}_{stat}"] = d - c

            result[f"abs_delta_{prop}_{stat}"] = abs(
                d - c
            )

            result[f"avg_{prop}_{stat}"] = (
                d + c
            ) / 2

    a = base["lat_a"]
    b = base["lat_b"]
    c = base["lat_c"]

    alpha = np.radians(base["lat_alpha"])
    beta = np.radians(base["lat_beta"])
    gamma = np.radians(base["lat_gamma"])

    volume_term = (
        1
        + 2 * np.cos(alpha)
        * np.cos(beta)
        * np.cos(gamma)
        - np.cos(alpha) ** 2
        - np.cos(beta) ** 2
        - np.cos(gamma) ** 2
    )

    result.update({
        "lattice_ratio_ab": a / b,
        "lattice_ratio_bc": b / c,
        "lattice_ratio_ac": a / c,
        "lattice_mean": (a + b + c) / 3,
        "lattice_anisotropy": (
            max(a, b, c) / min(a, b, c)
        ),
        "lattice_volume": (
            a * b * c
            * np.sqrt(max(volume_term, 0))
        )
    })

    return result


# ==========================================
# V4: ENDPOINT MATERIAL FEATURES
# ==========================================

def extract_endpoint(doc, formula):

    if doc is None:
        raise ValueError("Endpoint material is required.")

    expected = Composition(
        formula
    ).fractional_composition

    actual = Composition(
        doc["formula_pretty"]
    ).fractional_composition

    elements = set(expected.elements) | set(
        actual.elements
    )

    if not all(
        np.isclose(
            float(expected[e]),
            float(actual[e]),
            atol=1e-6,
            rtol=0
        )
        for e in elements
    ):

        raise ValueError(
            "Endpoint formula does not match material."
        )

    structure = doc["structure"]

    if not isinstance(structure, Structure):

        structure = Structure.from_dict(structure)

    comp = structure.composition

    structure_comp = comp.fractional_composition

    elements = set(expected.elements) | set(
        structure_comp.elements
    )

    if not all(
        np.isclose(
            float(expected[e]),
            float(structure_comp[e]),
            atol=1e-6,
            rtol=0
        )
        for e in elements
    ):

        raise ValueError(
            "Endpoint structure composition mismatch."
        )

    natoms = float(comp.num_atoms)

    li_atoms = float(comp["Li"])

    non_li_atoms = natoms - li_atoms

    lengths = np.sort(structure.lattice.abc)

    angles = np.sort(structure.lattice.angles)

    symmetry = doc.get("symmetry") or {}

    magnetization = number(
        doc.get("total_magnetization")
    )

    result = {

        "density": number(doc.get("density")),

        "band_gap": number(doc.get("band_gap")),

        "is_metal": number(doc.get("is_metal")),

        "volume_per_atom":
            structure.volume / natoms,

        "volume_per_non_li_atom":
            structure.volume / non_li_atoms
            if non_li_atoms > 0 else np.nan,

        "magnetization_per_atom":
            magnetization / natoms,

        "abs_magnetization_per_atom":
            abs(magnetization) / natoms,

        "spacegroup":
            number(symmetry.get("number")),

        "li_fraction":
            li_atoms / natoms,

        "number_elements":
            len(comp.elements),

        "lattice_min": lengths[0],

        "lattice_mid": lengths[1],

        "lattice_max": lengths[2],

        "lattice_ratio":
            lengths[2] / lengths[0],

        "lattice_anisotropy":
            np.std(lengths) / np.mean(lengths),

        "angle_min": angles[0],

        "angle_mid": angles[1],

        "angle_max": angles[2],

        "angle_mean": np.mean(angles),

        "angle_std": np.std(angles),

        "mean_atomic_mass":
            float(comp.weight) / natoms
    }

    crystal = str(
        symmetry.get("crystal_system", "")
    ).lower().split(".")[-1]

    for system in SYSTEMS:

        result[f"crystal_{system}"] = (
            float(crystal == system)
            if crystal in SYSTEMS else np.nan
        )

    return result


def extract_v4(
    charge_material,
    discharge_material,
    formula_charge,
    formula_discharge
):

    charge = extract_endpoint(
        charge_material,
        formula_charge
    )

    discharge = extract_endpoint(
        discharge_material,
        formula_discharge
    )

    result = {
        "v4_charge_missing": 0,
        "v4_discharge_missing": 0
    }

    for name in charge:

        c = charge[name]
        d = discharge[name]

        result[f"v4_charge_{name}"] = c

        result[f"v4_discharge_{name}"] = d

        result[f"v4_delta_{name}"] = d - c

        result[f"v4_abs_delta_{name}"] = abs(d - c)

        result[f"v4_mean_{name}"] = (c + d) / 2

    return result


# ==========================================
# V7: MAGPIE FEATURES
# ==========================================

def extract_v7(
    formula_charge,
    formula_discharge
):

    charge = np.asarray(
        magpie.featurize(
            Composition(formula_charge)
        ),
        dtype=float
    )

    discharge = np.asarray(
        magpie.featurize(
            Composition(formula_discharge)
        ),
        dtype=float
    )

    result = {}

    for i, label in enumerate(MAGPIE_LABELS):

        result[f"v7_charge_{label}"] = charge[i]

        result[f"v7_discharge_{label}"] = discharge[i]

        result[f"v7_delta_{label}"] = (
            discharge[i] - charge[i]
        )

    return result


# ==========================================
# COMPLETE FEATURE EXTRACTION
# ==========================================

def extract_features(
    formula_charge,
    formula_discharge,
    fracA_charge,
    fracA_discharge,
    host_structure,
    charge_material,
    discharge_material
):

    features = extract_v1(
        formula_charge,
        formula_discharge,
        fracA_charge,
        fracA_discharge,
        host_structure
    )

    features.update(
        extract_v3(features)
    )

    features.update(
        extract_v4(
            charge_material,
            discharge_material,
            formula_charge,
            formula_discharge
        )
    )

    features.update(
        extract_v7(
            formula_charge,
            formula_discharge
        )
    )

    missing_selected = [
        name for name in SELECTED_FEATURES
        if name not in features
    ]

    if missing_selected:

        raise ValueError(
            "Selected descriptors not generated: "
            + str(missing_selected)
        )

    result = {
        name: number(features.get(name, np.nan))
        for name in INPUT_FEATURES
    }

    missing_selected_values = [
        name for name in SELECTED_FEATURES
        if not np.isfinite(result[name])
    ]

    if missing_selected_values:

        raise ValueError(
            "Missing selected descriptor values: "
            + str(missing_selected_values)
        )

    return result


# ==========================================
# MODULE VERIFICATION
# ==========================================

if __name__ == "__main__":

    print("Feature extraction module loaded.")

    print(
        "Magpie descriptors:",
        len(MAGPIE_LABELS)
    )

    print(
        "Required descriptors:",
        len(INPUT_FEATURES)
    )

    print(
        "Selected features:",
        len(SELECTED_FEATURES)
    )

    print("Feature extraction module ready.")