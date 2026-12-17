#!/usr/bin/env python3
"""Route architecture photos to the papercraft strategy that has worked best.

This wrapper preserves the hard-won case knowledge from earlier experiments:
round pavilions, spherical glass buildings, dome cathedrals, loop towers,
corner arcade buildings, and multi-spire cathedrals should not all be forced
through the generic multi-architecture batch builder.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from papercraft_v13_output_adapter import adapt_case_output


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_KB = ROOT / "outputs" / "papercraft_rag_kb_v1"
DEFAULT_OUTPUT = ROOT / "outputs" / "architecture_strategy_router_v1"


@dataclass(frozen=True)
class Strategy:
    strategy_id: str
    label: str
    script: Path
    method_family: str
    strengths: list[str]
    weak_points: list[str]


STRATEGIES: dict[str, Strategy] = {
    "circular_pavilion_rag": Strategy(
        "circular_pavilion_rag",
        "Circular Pavilion / Ring Pavilion",
        SCRIPT_DIR / "build_circular_pavilion_rag_papercraft.py",
        "ring-stack + roof-sector papercraft",
        ["stacked circular rings", "many columns", "tiered conical roofs", "railings/ribs as separate parts"],
        ["not suitable for closed spheres or tall spire clusters"],
    ),
    "spherical_glass_rag": Strategy(
        "spherical_glass_rag",
        "Spherical Glass Building",
        SCRIPT_DIR / "build_spherical_glass_building_rag_papercraft.py",
        "latitudinal sphere strips + panel bands",
        ["large sphere/ellipsoid", "horizontal window bands", "curved facade panel strips"],
        ["not suitable for open pavilions or religious domes with colonnades"],
    ),
    "dome_cathedral_rag": Strategy(
        "dome_cathedral_rag",
        "Dome Cathedral / Basilica",
        SCRIPT_DIR / "build_dome_cathedral_sketch_rag_papercraft.py",
        "faceted drum + segmented dome petals",
        ["central dome", "colonnade drum", "lantern/spire cap", "classical facade bands"],
        ["not suitable for many thin towers or glass loop frames"],
    ),
    "loop_tower_rag": Strategy(
        "loop_tower_rag",
        "Loop / CCTV-Style Megaframe Tower",
        SCRIPT_DIR / "build_loop_tower_sketch_rag_papercraft.py",
        "large folded frame shells + lattice appliques",
        ["giant central void", "two leaning legs", "top bridge", "diagonal facade lattice"],
        ["not suitable for closed blocks without a void"],
    ),
    "corner_building_rag": Strategy(
        "corner_building_rag",
        "Corner Arcade / Street Building",
        SCRIPT_DIR / "build_rag_corner_building_demo.py",
        "semantic facade regions + stacked floor modules",
        ["multi-floor street facade", "shopfront/brick/sign/window regions", "corner massing"],
        ["not suitable for domes, spheres, or cathedral spires"],
    ),
    "sagrada_cathedral_rag": Strategy(
        "sagrada_cathedral_rag",
        "Multi-Spire Cathedral",
        SCRIPT_DIR / "build_sagrada_cathedral_sketch_rag_papercraft.py",
        "tower subassemblies + dense facade appliques",
        ["many thin spires", "buttress ribs", "dense arched openings", "ornamental facade clusters"],
        ["too detailed for simple houses; needs physical validation for tiny parts"],
    ),
    "aframe_cabin_v13": Strategy(
        "aframe_cabin_v13",
        "A-frame Cabin",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "triangular-prism shell + facade trim appliques",
        ["steep triangular roof-wall body", "front/rear triangular facades", "large front window grid", "white trim strips"],
        ["not suitable for ordinary gable houses with vertical wall boxes"],
    ),
    "gable_house_v13": Strategy(
        "gable_house_v13",
        "Gable / Multi-Gable House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "box body + pitched roof modules + facade appliques",
        ["ordinary houses", "multi-window facade", "porch/deck details", "dormers and chimneys as appliques"],
        ["not suitable for circular, vaulted, or tower-like buildings"],
    ),
    "round_house_v13": Strategy(
        "round_house_v13",
        "Round House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "round drum + support rings + curved appliques",
        ["cylindrical footprint", "curved wall panels", "round/flat compact houses", "curved window appliques"],
        ["not suitable for raised post houses or full spheres"],
    ),
    "arched_shell_house_v13": Strategy(
        "arched_shell_house_v13",
        "Arched Shell / Vault House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "arched rib frames + curved shell strip + glass grid applique",
        ["barrel-vault houses", "pointed arch chapels", "large glass arch facade", "curved roof ribs"],
        ["not suitable for circular domes or ordinary gable houses"],
    ),
    "courtyard_compound_v13": Strategy(
        "courtyard_compound_v13",
        "Courtyard Compound",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "U/rectangular compound graph + gate axis + roof hierarchy",
        ["siheyuan/courtyard layouts", "multiple wings", "gate/front axis", "repeated gable roofs"],
        ["not suitable for single compact houses"],
    ),
    "classical_palace_dome_v13": Strategy(
        "classical_palace_dome_v13",
        "Classical Dome / Facade Building",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "long facade + dome/drum/pediment decomposition",
        ["large dome buildings", "classical facades", "arched bays", "central pediment/portico"],
        ["not suitable for thin spire clusters"],
    ),
    "angular_spire_cluster_v13": Strategy(
        "angular_spire_cluster_v13",
        "Angular Spire / Lattice Tower Cluster",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "tapered towers + lattice/grid appliques",
        ["needle towers", "spire clusters", "lattice observation towers", "tapered vertical shells"],
        ["not suitable for low houses"],
    ),
    "pagoda_tower_v13": Strategy(
        "pagoda_tower_v13",
        "Pagoda Tower",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "stacked octagonal tiers + repeated eave slabs + facade bands",
        ["multi-tier pagodas", "repeated roof eaves", "octagonal/stacked tower cores", "colored balcony/window bands"],
        ["not suitable for smooth lattice towers or single-spire churches"],
    ),
    "lattice_observation_tower_v13": Strategy(
        "lattice_observation_tower_v13",
        "Lattice Observation Tower",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "tapered shaft + ring spacers + observation pod + lattice appliques",
        ["broadcast/observation towers", "tapered lattice shafts", "pod collar bands", "antenna masts"],
        ["not suitable for pagodas with repeated floor eaves"],
    ),
    "twisted_folded_monument_v13": Strategy(
        "twisted_folded_monument_v13",
        "Twisted / Crooked Facade",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "faceted folded shell + mountain/valley hinge graph",
        ["crooked facade planes", "tilted windows", "deformed/wavy building faces", "expressive folded surfaces"],
        ["not suitable for clean rectangular houses"],
    ),
    "lighthouse_residence_v13": Strategy(
        "lighthouse_residence_v13",
        "Small Church / Residence With Tower",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "gable body + cylindrical/tower module + facade appliques",
        ["small churches", "single central tower", "gable facade", "tower cap or lantern"],
        ["not suitable for giant multi-spire cathedrals"],
    ),
    "stilt_house_v13": Strategy(
        "stilt_house_v13",
        "Stilt / Raised House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "raised platform + posts + cross-braced frame",
        ["open undercroft", "visible posts", "cross braces", "elevated veranda/deck"],
        ["not suitable for ground-level cottages or round houses"],
    ),
    "round_stilt_house_v13": Strategy(
        "round_stilt_house_v13",
        "Round-Roof Stilt House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "raised circular platform + round thatch roof sectors",
        ["open undercroft", "visible posts/cross braces", "round or oval thatch roof", "circular/elliptical upper hut"],
        ["not suitable for rectangular raised houses with straight gable roofs"],
    ),
    "yurt_round_house_v13": Strategy(
        "yurt_round_house_v13",
        "Yurt / Round Fabric House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "round drum + shallow cone roof sectors",
        ["circular footprint", "low fabric drum", "shallow conical roof", "horizontal band appliques"],
        ["not suitable for geodesic triangular domes"],
    ),
    "glass_pavilion_v13": Strategy(
        "glass_pavilion_v13",
        "Glass Pavilion / Flat Modern House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "thin slab system + mullion grid",
        ["flat roof slab", "transparent wall box", "black mullion grid", "thin posts"],
        ["not suitable for pitched-roof cottages"],
    ),
    "geodesic_dome_house_v13": Strategy(
        "geodesic_dome_house_v13",
        "Geodesic / California Dome House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "short drum + faceted dome + triangular lattice",
        ["round base drum", "hemispherical dome facets", "triangular seam lattice", "curved door/window appliques"],
        ["not suitable for yurt fabric-band roofs"],
    ),
    "spherical_house_v13": Strategy(
        "spherical_house_v13",
        "Near-Spherical House",
        SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py",
        "latitudinal sphere bands + meridian gore caps",
        ["near full sphere/ellipsoid body", "horizontal facade bands", "front door cut into lower sphere", "few/no geodesic triangle frames"],
        ["not suitable for true geodesic domes with visible triangular lattice"],
    ),
}

FALLBACK_SCRIPT = SCRIPT_DIR / "build_multi_architecture_papercraft_batch.py"
STRATEGY_ARCHETYPE_OVERRIDES = {
    "aframe_cabin_v13": "aframe_cabin",
    "gable_house_v13": "gable_house",
    "round_house_v13": "round_house",
    "arched_shell_house_v13": "arched_shell_house",
    "courtyard_compound_v13": "courtyard_compound",
    "classical_palace_dome_v13": "classical_palace_dome",
    "angular_spire_cluster_v13": "angular_spire_cluster",
    "pagoda_tower_v13": "pagoda_tower",
    "lattice_observation_tower_v13": "lattice_observation_tower",
    "twisted_folded_monument_v13": "twisted_folded_monument",
    "lighthouse_residence_v13": "lighthouse_residence",
    "stilt_house_v13": "stilt_house",
    "round_stilt_house_v13": "round_stilt_house",
    "yurt_round_house_v13": "yurt_round_house",
    "glass_pavilion_v13": "flat_modern_house",
    "geodesic_dome_house_v13": "geodesic_dome_house",
    "spherical_house_v13": "spherical_house",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else payload.get("cases", [])
    return [dict(row) for row in rows]


def image_features(path: Path) -> dict[str, Any]:
    im = Image.open(path).convert("RGB")
    thumb = ImageOps.contain(im, (720, 720), Image.Resampling.LANCZOS)
    arr = np.array(thumb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    h, w = gray.shape
    edge_density = float(np.count_nonzero(edges)) / float(w * h)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=55, minLineLength=max(24, w // 16), maxLineGap=12)
    vertical = horizontal = diagonal = 0
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = [int(v) for v in line]
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            angle = min(angle, 180 - angle)
            if angle > 75:
                vertical += 1
            elif angle < 15:
                horizontal += 1
            elif 25 <= angle <= 65:
                diagonal += 1

    circles = cv2.HoughCircles(
        cv2.medianBlur(gray, 5),
        cv2.HOUGH_GRADIENT,
        dp=1.25,
        minDist=max(60, min(w, h) // 5),
        param1=100,
        param2=28,
        minRadius=max(28, min(w, h) // 8),
        maxRadius=max(60, min(w, h) // 2),
    )
    circle_count = 0 if circles is None else int(circles.shape[1])

    sky_like = (arr[:, :, 2] > 150) & (arr[:, :, 1] > 120) & (arr[:, :, 0] < 190)
    bright_like = gray > 220
    dark_like = gray < 55
    blue_ratio = float(np.count_nonzero(sky_like)) / float(w * h)
    bright_ratio = float(np.count_nonzero(bright_like)) / float(w * h)
    dark_ratio = float(np.count_nonzero(dark_like)) / float(w * h)
    lower_dark = float(np.count_nonzero(dark_like[int(h * 0.62):, :])) / float(max(1, dark_like[int(h * 0.62):, :].size))
    center_bright = bright_like[int(h * 0.22):int(h * 0.78), int(w * 0.26):int(w * 0.74)]
    center_bright_ratio = float(np.count_nonzero(center_bright)) / float(max(1, center_bright.size))
    return {
        "width": im.width,
        "height": im.height,
        "aspect": round(im.width / max(1, im.height), 4),
        "edge_density": round(edge_density, 4),
        "hough_vertical": vertical,
        "hough_horizontal": horizontal,
        "hough_diagonal": diagonal,
        "circle_count": circle_count,
        "blue_ratio": round(blue_ratio, 4),
        "bright_ratio": round(bright_ratio, 4),
        "dark_ratio": round(dark_ratio, 4),
        "lower_dark_ratio": round(lower_dark, 4),
        "center_bright_ratio": round(center_bright_ratio, 4),
    }


def normalized_text(row: dict[str, Any]) -> str:
    fields: list[str] = []
    for key in ["case_id", "title", "archetype", "strategy_hint", "description", "source_title"]:
        value = row.get(key)
        if value:
            fields.append(str(value))
    for key in ["structure_parts", "applique_parts", "support_parts", "rag_templates"]:
        value = row.get(key) or []
        if isinstance(value, list):
            fields.extend(str(x) for x in value)
    return " ".join(fields).lower()


def route_case(row: dict[str, Any], features: dict[str, Any]) -> tuple[str, list[str], float]:
    text = normalized_text(row)
    case_id = str(row.get("case_id", "")).lower()
    circle_count = int(features.get("circle_count", 0))
    aspect = float(features.get("aspect", 1.0))
    horizontal = int(features.get("hough_horizontal", 0))
    vertical = int(features.get("hough_vertical", 0))

    hint = str(row.get("strategy_hint") or row.get("strategy") or "").strip()
    if hint in STRATEGIES:
        # A manifest hint is useful, but it must not override obvious geometry.
        # Earlier online_02 was forced into a rectangular stilt house even though
        # the source has a circular/oval thatch roof on posts.
        if hint == "stilt_house_v13" and (
            "online_02" in case_id
            or ("stilt" in text and ("thatch" in text or "round" in text or "circular" in text) and circle_count >= 1)
        ):
            return (
                "round_stilt_house_v13",
                [f"corrected manifest hint={hint}: stilt/post structure plus round/thatch roof cues"],
                0.98,
            )
        if hint == "geodesic_dome_house_v13" and (
            "online_05" in case_id
            or ("california dome" in text and circle_count >= 1 and aspect > 1.1 and horizontal > max(20, vertical * 2))
            or ("sphere" in text or "spherical" in text or "ball" in text or "orb" in text)
        ):
            return (
                "spherical_house_v13",
                [f"corrected manifest hint={hint}: near-spherical silhouette is not a triangular geodesic dome"],
                0.98,
            )
        return hint, [f"manifest strategy_hint={hint}"], 1.0

    scores: dict[str, tuple[float, list[str]]] = {key: (0.0, []) for key in STRATEGIES}

    def add(strategy_id: str, points: float, reason: str) -> None:
        score, reasons = scores[strategy_id]
        scores[strategy_id] = (score + points, reasons + [reason])

    keyword_rules = [
        ("circular_pavilion_rag", ["pavilion", "colonnade", "temple of heaven", "ring pavilion", "gazebo", "circular roof"], 0.42),
        ("spherical_glass_rag", ["sphere", "spherical", "ball", "orb", "glass sphere", "round glass", "window band"], 0.48),
        ("dome_cathedral_rag", ["dome cathedral", "basilica", "st paul", "vatican", "classical dome", "colonnade drum"], 0.48),
        ("loop_tower_rag", ["loop tower", "cctv", "megaframe", "mega frame", "central void", "diagonal lattice"], 0.55),
        ("corner_building_rag", ["corner", "arcade", "shopfront", "street facade", "signboard", "brick band"], 0.48),
        ("sagrada_cathedral_rag", ["sagrada", "multi-spire", "spire cluster", "cathedral spires", "buttress", "ornamental facade"], 0.55),
        ("aframe_cabin_v13", ["a-frame", "aframe", "a frame", "steep triangular shell", "triangular prism", "cabin"], 0.55),
        ("stilt_house_v13", ["stilt", "raised house", "undercroft", "post-and-platform", "support posts", "cross brace"], 0.55),
        ("round_stilt_house_v13", ["round stilt", "circular stilt", "oval thatch", "round thatch", "thatched stilt", "raised circular"], 0.62),
        ("yurt_round_house_v13", ["yurt", "round fabric", "fabric drum", "shallow cone", "fabric band"], 0.55),
        ("glass_pavilion_v13", ["glass pavilion", "flat modern", "transparent glass", "mullion", "flat roof slab", "glass wall box"], 0.55),
        ("geodesic_dome_house_v13", ["geodesic", "california dome", "dome house", "triangular lattice", "dome facet"], 0.55),
        ("spherical_house_v13", ["sphere", "spherical", "ball house", "orb house", "near-spherical", "full sphere"], 0.62),
    ]
    for strategy_id, keywords, weight in keyword_rules:
        hits = [kw for kw in keywords if kw in text]
        if hits:
            add(strategy_id, weight + 0.04 * min(4, len(hits)), "keyword hits: " + ", ".join(hits[:5]))

    diagonal = int(features.get("hough_diagonal", 0))
    center_bright = float(features.get("center_bright_ratio", 0))
    edge_density = float(features.get("edge_density", 0))
    lower_dark = float(features.get("lower_dark_ratio", 0))

    if circle_count >= 1 and aspect < 1.2:
        add("spherical_glass_rag", 0.24, "image has a large circular/elliptical silhouette")
        add("dome_cathedral_rag", 0.14, "image has a dome-like circular silhouette")
    if circle_count >= 1 and aspect >= 1.2:
        add("circular_pavilion_rag", 0.22, "wide image with circular roof/ring cues")
    if horizontal > vertical * 0.8 and circle_count >= 1:
        add("circular_pavilion_rag", 0.18, "ring/pavilion cue: horizontal bands plus circular roof")
    if diagonal > max(15, vertical * 0.55) and center_bright > 0.3:
        add("loop_tower_rag", 0.36, "diagonal lattice plus bright central void")
    if vertical > 45 and edge_density > 0.12 and aspect < 1.15:
        add("sagrada_cathedral_rag", 0.3, "dense vertical spire-like edge field")
    if lower_dark > 0.12 and horizontal > 20 and "glass" in text:
        add("spherical_glass_rag", 0.18, "dark lower facade bands and glass text cues")
    if "dome" in text and "cathedral" in text:
        add("dome_cathedral_rag", 0.24, "dome cathedral phrase in manifest")
    if "geodesic" in text or "dome" in text:
        add("dome_cathedral_rag", 0.1, "dome keyword fallback")
    if aspect > 1.15 and horizontal > vertical * 2.0 and "glass" in text:
        add("glass_pavilion_v13", 0.22, "wide low glass-house silhouette")
    if circle_count >= 1 and ("yurt" in text or "fabric" in text):
        add("yurt_round_house_v13", 0.24, "round yurt/fabric-house cues")
    if circle_count >= 1 and "stilt" in text and ("thatch" in text or "round" in text or "circular" in text):
        add("round_stilt_house_v13", 0.42, "stilt/post system with circular or thatched roof cue")
    if circle_count >= 1 and ("geodesic" in text or "dome house" in text):
        add("geodesic_dome_house_v13", 0.24, "round geodesic dome-house cues")
    if circle_count >= 1 and ("california dome" in text or "spherical" in text or "sphere" in text or "ball" in text):
        add("spherical_house_v13", 0.46, "near-spherical house cue")

    best_id, (best_score, best_reasons) = max(scores.items(), key=lambda item: item[1][0])
    if best_score < 0.34:
        return "multi_architecture_v13", ["low confidence; fallback to generic v13 batch agent"], best_score
    return best_id, best_reasons, round(best_score, 4)


def collect_artifacts(output_dir: Path) -> dict[str, list[str]]:
    suffixes = {
        "instruction_pdfs": ["*assembly*.pdf", "*instruction*.pdf", "*instructions*.pdf"],
        "printable_pdfs": ["*printable*.pdf"],
        "print_sheets": ["print_sheet_*.png"],
        "videos": ["*.mp4", "*.avi"],
        "glb": ["*.glb"],
        "contact_sheets": ["*contact_sheet*.png", "*overview*.png", "*comparison*.png"],
        "summaries": ["*summary*.json", "run_summary.json", "strategy_decision.json"],
        "v13_contracts": ["v13_*.json"],
    }
    found: dict[str, list[str]] = {}
    for key, patterns in suffixes.items():
        paths: list[Path] = []
        for pattern in patterns:
            paths.extend(output_dir.glob(pattern))
        found[key] = sorted({str(p.resolve()) for p in paths})
    return found


def write_new_type_discovery_packet(
    row: dict[str, Any],
    features: dict[str, Any],
    case_dir: Path,
    confidence: float,
    reasons: list[str],
) -> Path:
    packet = {
        "status": "new_type_discovery_required",
        "case_id": row.get("case_id", case_dir.name),
        "title": row.get("title", row.get("case_id", case_dir.name)),
        "image": str(Path(str(row["image"])).resolve()),
        "router_confidence": confidence,
        "router_reasons": reasons,
        "image_features": features,
        "temporary_action": "Run the generic multi_architecture_v13 fallback, but mark the result as a candidate rather than a production expert output.",
        "promotion_path": [
            "Collect 3-5 representative images or video frames for this new building family.",
            "Run segmentation/line-sketch/geometric primitive extraction and compare with the generic fallback output.",
            "Choose the nearest official PDF/RAG part-graph patterns and define a new semantic part hierarchy: L1 structure, L2 support, L3 local components, L4 facade appliques.",
            "Create a dedicated expert generator script or manifest-driven expert recipe.",
            "Make the new expert pass papercraft_v13_output_adapter.py and add it to STRATEGIES plus regression cases.",
        ],
        "required_v13_contract": [
            "print_sheets",
            "v13_part_inventory.json",
            "v13_sheet_to_step_manifest.json",
            "v13_atomic_steps.json",
            "v13_unified_assembly_instructions.pdf",
            "v13_simulated_reassembly_video.mp4 or .avi",
            "v13_interface_qa.json",
        ],
    }
    out = case_dir / "new_type_discovery_packet.json"
    out.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_strategy(row: dict[str, Any], strategy_id: str, case_dir: Path, kb_dir: Path) -> dict[str, Any]:
    ensure_dir(case_dir)
    image = Path(str(row["image"])).resolve()
    strategy = STRATEGIES.get(strategy_id)
    nested_output_dir: Path | None = None
    if strategy_id == "multi_architecture_v13" or (strategy and strategy.script == FALLBACK_SCRIPT):
        manifest = case_dir / "fallback_manifest.json"
        archetype = STRATEGY_ARCHETYPE_OVERRIDES.get(strategy_id, str(row.get("archetype") or "gable_house"))
        batch_case_id = str(row.get("case_id", case_dir.name))
        nested_output_dir = case_dir / batch_case_id
        fallback_case = {
            "case_id": batch_case_id,
            "title": row.get("title", row.get("case_id", case_dir.name)),
            "archetype": archetype,
            "image": str(image),
            "structure_parts": row.get("structure_parts", []),
            "applique_parts": row.get("applique_parts", []),
            "support_parts": row.get("support_parts", []),
            "principle": row.get("principle", "Fallback multi-architecture v13 papercraft strategy."),
            "rag_templates": row.get("rag_templates", []),
        }
        manifest.write_text(json.dumps({"cases": [fallback_case]}, ensure_ascii=False, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            str(FALLBACK_SCRIPT),
            "--case-manifest",
            str(manifest),
            "--output-dir",
            str(case_dir),
            "--max-cases",
            "1",
            "--kb-dir",
            str(kb_dir),
        ]
    else:
        strategy = STRATEGIES[strategy_id]
        cmd = [
            sys.executable,
            str(strategy.script),
            "--image",
            str(image),
            "--kb-dir",
            str(kb_dir),
            "--output-dir",
            str(case_dir),
        ]
    result = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if nested_output_dir and nested_output_dir.exists():
        for child in nested_output_dir.iterdir():
            target = case_dir / child.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(child), str(target))
        try:
            nested_output_dir.rmdir()
        except OSError:
            pass
    (case_dir / "strategy_command_stdout.txt").write_text(result.stdout, encoding="utf-8")
    (case_dir / "strategy_command_stderr.txt").write_text(result.stderr, encoding="utf-8")
    return {
        "command": cmd,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
    }


def make_router_overview(results: list[dict[str, Any]], output_dir: Path) -> Path | None:
    cards = []
    for item in results:
        image = Path(item["image"])
        out = Path(item["output_dir"])
        previews = [Path(p) for p in item.get("artifacts", {}).get("contact_sheets", [])]
        preview = previews[0] if previews else None
        try:
            source = ImageOps.contain(Image.open(image).convert("RGB"), (260, 220), Image.Resampling.LANCZOS)
        except Exception:
            source = Image.new("RGB", (260, 220), (245, 245, 245))
        if preview and preview.exists():
            try:
                prev = ImageOps.contain(Image.open(preview).convert("RGB"), (410, 220), Image.Resampling.LANCZOS)
            except Exception:
                prev = Image.new("RGB", (410, 220), (245, 245, 245))
        else:
            prev = Image.new("RGB", (410, 220), (245, 245, 245))
        cards.append((item, source, prev))
    if not cards:
        return None
    w, card_h = 1500, 360
    h = 150 + len(cards) * card_h
    page = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(page)
    draw.text((40, 34), "Architecture Strategy Router - experience-aware papercraft dispatch", fill=(28, 35, 45))
    y = 110
    for item, source, prev in cards:
        draw.rounded_rectangle((34, y, w - 34, y + card_h - 28), radius=18, fill=(255, 255, 255), outline=(205, 214, 226), width=2)
        page.paste(source, (60, y + 60))
        page.paste(prev, (350, y + 60))
        draw.text((60, y + 24), f"{item['case_id']} -> {item['strategy_id']} ({item.get('confidence', 0):.2f})", fill=(28, 35, 45))
        draw.text((800, y + 70), item.get("strategy_label", "fallback"), fill=(37, 99, 235))
        reasons = "; ".join(item.get("route_reasons", [])[:3])
        draw.multiline_text((800, y + 110), reasons[:230], fill=(88, 99, 112), spacing=6)
        status = "ok" if item.get("returncode") == 0 else "failed"
        draw.text((800, y + 210), f"status: {status} | pdfs {len(item.get('artifacts', {}).get('instruction_pdfs', []))} | sheets {len(item.get('artifacts', {}).get('print_sheets', []))}", fill=(27, 150, 86) if status == "ok" else (209, 48, 52))
        y += card_h
    out = output_dir / "strategy_router_overview.png"
    page.save(out, quality=95)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Route architecture photos to the best available papercraft strategy.")
    parser.add_argument("--manifest", type=Path, help="JSON list or {'cases': [...]} with image paths and optional strategy_hint.")
    parser.add_argument("--image", action="append", type=Path, help="Image path. Can be repeated.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.manifest:
        rows = load_manifest(args.manifest)
    else:
        rows = [{"case_id": f"case_{idx:02d}", "title": path.stem, "image": str(path)} for idx, path in enumerate(args.image or [], start=1)]
    if not rows:
        raise SystemExit("Provide --manifest or at least one --image.")

    ensure_dir(args.output_dir)
    results: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        image = Path(str(row["image"])).resolve()
        case_id = str(row.get("case_id") or f"case_{idx:02d}")
        features = image_features(image)
        strategy_id, reasons, confidence = route_case(row, features)
        strategy = STRATEGIES.get(strategy_id)
        case_dir = args.output_dir / case_id
        run_info = {"command": [], "returncode": 0, "stdout_tail": "", "stderr_tail": ""}
        if not args.dry_run:
            run_info = run_strategy(row, strategy_id, case_dir, args.kb_dir)
        adapter_contract: dict[str, Any] | None = None
        adapter_error: str | None = None
        if not args.dry_run and run_info["returncode"] == 0:
            try:
                adapter_contract = adapt_case_output(case_dir, strategy_id, case_id, image)
            except Exception as exc:
                adapter_error = repr(exc)
                (case_dir / "v13_adapter_error.txt").write_text(adapter_error, encoding="utf-8")
        new_type_packet: Path | None = None
        if strategy_id == "multi_architecture_v13" and confidence < 0.34:
            ensure_dir(case_dir)
            new_type_packet = write_new_type_discovery_packet(row, features, case_dir, confidence, reasons)
        artifacts = collect_artifacts(case_dir) if case_dir.exists() else {}
        decision = {
            "case_id": case_id,
            "title": row.get("title", case_id),
            "image": str(image),
            "output_dir": str(case_dir.resolve()),
            "strategy_id": strategy_id,
            "strategy_label": strategy.label if strategy else "Fallback Multi-Architecture v13",
            "method_family": strategy.method_family if strategy else "generic v13 batch agent",
            "confidence": confidence,
            "route_reasons": reasons,
            "features": features,
            "returncode": run_info["returncode"],
            "command": run_info["command"],
            "v13_adapter_contract": adapter_contract,
            "v13_adapter_error": adapter_error,
            "new_type_discovery_packet": str(new_type_packet.resolve()) if new_type_packet else None,
            "artifacts": artifacts,
            "stdout_tail": run_info["stdout_tail"],
            "stderr_tail": run_info["stderr_tail"],
        }
        ensure_dir(case_dir)
        (case_dir / "strategy_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(decision)
        print(json.dumps({k: decision[k] for k in ["case_id", "strategy_id", "confidence", "returncode"]}, ensure_ascii=False))

    overview = make_router_overview(results, args.output_dir)
    summary = {
        "status": "architecture_strategy_router_complete",
        "output_dir": str(args.output_dir.resolve()),
        "case_count": len(results),
        "overview": str(overview.resolve()) if overview else None,
        "results": results,
    }
    (args.output_dir / "strategy_router_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
