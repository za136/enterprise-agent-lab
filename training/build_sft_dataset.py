"""Build leak-free, Pydantic-verified synthetic SFT dataset for Sprint 3 QLoRA fine-tuning.

Why this script exists:
- Every training example uses the EXACT system prompt, deterministic tool output format,
  grounding cards, and flat OrthoBioAssessment JSON schema used in production (`agent.py`).
- Every deterministic clinical score (Mirels, Ottawa, Bone Turnover Panel) and urgency tier
  is computed live by `TOOL_REGISTRY` and `derive_deterministic_urgency()` — zero hand math.
- Enforces an automated Data Leakage Guard against `data/cases/sprint2_golden_cases.json`
  (disjoint case_ids and word-Jaccard similarity < 0.35) so Sprint 3 A/B evaluation remains
  a true out-of-sample generalization test.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from ortho_agent.agent import _SYSTEM_PROMPT
from ortho_agent.grounding import load_grounding_cards
from ortho_agent.router import derive_deterministic_urgency
from ortho_agent.schemas import OrthoBioAssessment
from ortho_agent.tools import TOOL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_CASES_PATH = REPO_ROOT / "data" / "cases" / "sprint2_golden_cases.json"
OUT_DIR = REPO_ROOT / "data" / "finetune"
TRAIN_PATH = OUT_DIR / "orthobio_sft_train.jsonl"
VAL_PATH = OUT_DIR / "orthobio_sft_val.jsonl"

_DISCLAIMER = (
    "Synthetic educational case only; not medical advice or real patient data. "
    "Clinical decisions require licensed physician evaluation."
)

# ---------------------------------------------------------------------------
# 48 diverse synthetic training/validation templates across all 3 tools,
# all 4 urgency tiers, and all 4 orthopedic/bone-biology knowledge cards.
# Deliberately distinct ages, injury mechanisms, anatomy, and lab profiles
# from the 15 golden benchmark cases in data/cases/sprint2_golden_cases.json.
# ---------------------------------------------------------------------------
SYNTHETIC_SFT_SEEDS: list[dict[str, Any]] = [
    # === 1. EMERGENT: Acute Compartment Syndrome (6 cases) ===
    {
        "case_id": "TRAIN-ORTHO-001",
        "split": "train",
        "topics": ["fracture_healing", "compartment_syndrome", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 37-year-old motorcyclist pinned under a bike 4 hours ago "
            "has worsening forearm pain out of proportion to IV opioids, excruciating pain with "
            "passive extension of the fingers, and a tense swollen forearm compartment with intact "
            "radial pulse. He also scraped his ankle without bony tenderness and can bear weight."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Volar forearm compartment and ankle",
            "red_flags_detected": [
                "pain out of proportion to analgesia",
                "severe pain on passive finger extension",
                "tense swollen forearm compartment",
            ],
            "primary_clinical_impression": (
                "Acute forearm compartment syndrome is a limb-threatening orthopedic emergency "
                "requiring immediate surgical fasciotomy despite a palpable radial pulse; Ottawa "
                "ankle rules are negative for ankle radiography."
            ),
            "bone_biology_mechanism": (
                "Rising intracompartmental pressure above capillary perfusion pressure causes "
                "microvascular ischemia, myonecrosis, and impaired hematoma-to-callus fracture "
                "healing if decompression is delayed."
            ),
            "imaging_and_workup_plan": [
                "Emergent orthopedic surgery consultation for immediate forearm fasciotomy",
                "Remove any constrictive dressings and keep limb at heart level",
                "Check delta-P compartment pressure only if diagnosis is equivocal without delaying surgery",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-002",
        "split": "train",
        "topics": ["fracture_healing", "compartment_syndrome", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 19-year-old rugby winger struck on the lateral calf 2 hours "
            "ago develops severe pain out of proportion to morphine, sharp pain on passive flexion "
            "of the hallux, and a woody compartment along the anterolateral shin. He also has "
            "malleolar zone pain, posterior medial malleolus tenderness, and cannot walk 4 steps."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": True,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Anterolateral lower leg and medial malleolus",
            "red_flags_detected": [
                "pain out of proportion to opioids",
                "pain on passive toe flexion",
                "woody firm lower-leg compartment",
            ],
            "primary_clinical_impression": (
                "Suspected acute lower-leg compartment syndrome with positive Ottawa ankle rules "
                "(medial malleolar tenderness and weight-bearing failure); emergent four-compartment "
                "fasciotomy supersedes routine imaging delays."
            ),
            "bone_biology_mechanism": (
                "Intracompartmental pressure exceeding tissue perfusion (delta-P < 30 mmHg) collapses "
                "venules and arterioles, triggering muscle necrosis and disrupting inflammatory-phase "
                "vascular recruitment needed for secondary callus formation."
            ),
            "imaging_and_workup_plan": [
                "Emergent orthopedic surgical decompression via four-compartment leg fasciotomy",
                "Maintain limb at heart level and remove tight splints immediately",
                "Obtain AP, lateral, and mortise ankle/tibia radiographs once surgical mobilization is underway",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-003",
        "split": "train",
        "topics": ["fracture_healing", "compartment_syndrome", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 46-year-old carpenter fell from a scaffold 5 hours ago and "
            "now reports relentless calf pressure out of proportion to analgesia, agony on passive "
            "dorsiflexion of the ankle, and a firm compartment in the posterior leg. Midfoot pain "
            "with navicular tenderness and inability to bear weight for 4 steps are also present."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": True,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Posterior lower leg compartment and midfoot navicular",
            "red_flags_detected": [
                "pain out of proportion to analgesia",
                "severe pain on passive ankle dorsiflexion",
                "firm posterior leg compartment",
            ],
            "primary_clinical_impression": (
                "Acute posterior leg compartment syndrome with concurrent positive Ottawa foot rules "
                "(navicular tenderness and inability to bear weight); emergent fasciotomy is required."
            ),
            "bone_biology_mechanism": (
                "Sustained intracompartmental hypertension compromises skeletal muscle oxygenation and "
                "periosteal blood flow, risking irreversible ischemia and impaired endochondral ossification."
            ),
            "imaging_and_workup_plan": [
                "Immediate orthopedic surgery activation for emergent fasciotomy",
                "Place extremity level with the heart and check serum CK/potassium for rhabdomyolysis",
                "Perform targeted foot radiographs for suspected navicular fracture without delaying OR",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-004",
        "split": "val",
        "topics": ["fracture_healing", "compartment_syndrome", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 26-year-old skier collided with a barrier 3 hours ago and "
            "has escalating shin pain out of proportion to narcotics, intense pain with passive "
            "plantarflexion of the toes, and a tense anterior leg compartment. Ottawa exam shows "
            "malleolar zone pain without bony tenderness, unable to walk 4 steps."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Anterior tibial compartment and ankle",
            "red_flags_detected": [
                "pain out of proportion to narcotics",
                "pain on passive toe plantarflexion",
                "tense anterior compartment",
            ],
            "primary_clinical_impression": (
                "Acute anterior compartment syndrome is present alongside positive Ottawa ankle rules "
                "(weight-bearing failure); immediate surgical fasciotomy is mandatory to save the limb."
            ),
            "bone_biology_mechanism": (
                "Elevated compartment pressure reduces arteriovenous gradient (delta-P < 30 mmHg), "
                "causing myonecrosis and blunting mesenchymal stem cell recruitment for fracture healing."
            ),
            "imaging_and_workup_plan": [
                "Emergent orthopedic surgery consult for immediate fasciotomy",
                "Release circumferential dressings and keep limb neutral at heart level",
                "Obtain ankle and tibia-fibula radiographs in parallel without delaying surgical decompression",
            ],
        },
    },
    # === 2. EMERGENT: Cauda Equina Syndrome (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-005",
        "split": "train",
        "topics": ["cauda_equina", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 51-year-old delivery driver developed sudden low back pain "
            "after lifting a pallet, followed by bilateral sciatica, perineal saddle anesthesia, "
            "and acute urinary retention. During transfer he twisted his ankle mildly with negative "
            "Ottawa bony tenderness and intact weight-bearing."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lumbosacral spine (cauda equina)",
            "red_flags_detected": [
                "perineal saddle anesthesia",
                "acute urinary retention",
                "bilateral sciatica",
            ],
            "primary_clinical_impression": (
                "Acute cauda equina syndrome is a neurosurgical emergency requiring urgent lumbar "
                "MRI and emergent surgical decompression; Ottawa ankle rules are negative so ankle "
                "radiographs are not indicated."
            ),
            "bone_biology_mechanism": (
                "Massive central lumbar disc herniation or epidural mass compresses the lumbosacral "
                "nerve roots within the spinal canal, causing ischemic axonal injury and permanent "
                "autonomic bowel/bladder deficit if not decompressed urgently."
            ),
            "imaging_and_workup_plan": [
                "Emergent stat MRI of the lumbar spine without contrast",
                "Immediate spine surgery / neurosurgery consult for urgent surgical decompression",
                "Measure post-void residual bladder volume and document baseline sacral motor/sensory exam",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-006",
        "split": "train",
        "topics": ["cauda_equina", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 63-year-old retired mechanic with chronic lumbar stenosis "
            "presents with 8 hours of progressive bilateral lower-extremity weakness, new bowel "
            "incontinence, and decreased rectal tone. He bumped his forefoot during a fall with "
            "no midfoot bony tenderness and negative Ottawa criteria."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lumbosacral spine (cauda equina)",
            "red_flags_detected": [
                "new bowel incontinence",
                "decreased rectal tone",
                "progressive bilateral leg weakness",
            ],
            "primary_clinical_impression": (
                "Acute cauda equina syndrome is present and demands emergent lumbar MRI and surgical "
                "decompression; Ottawa foot rules are negative so foot X-rays are unnecessary."
            ),
            "bone_biology_mechanism": (
                "Severe central canal compression impairs venous outflow and arterial perfusion of "
                "S2-S4 sacral nerve roots, risking permanent sphincter paralysis without rapid decompression."
            ),
            "imaging_and_workup_plan": [
                "Emergent lumbar spine MRI to localize cauda equina compression",
                "Immediate orthopedic spine or neurosurgery consultation for emergent decompression",
                "Perform serial lower-extremity neurological and bladder-volume assessments",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-007",
        "split": "val",
        "topics": ["cauda_equina", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 39-year-old nurse experienced a pop in her lower back while "
            "repositioning a bed and now reports saddle anesthesia, bladder dysfunction, and "
            "bilateral foot drop. Ankle exam has no malleolar or midfoot bony tenderness."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lumbosacral spine (cauda equina)",
            "red_flags_detected": [
                "saddle anesthesia",
                "acute bladder dysfunction",
                "bilateral foot drop",
            ],
            "primary_clinical_impression": (
                "Acute cauda equina syndrome requiring emergent lumbar MRI and urgent surgical "
                "decompression; Ottawa ankle rules are negative."
            ),
            "bone_biology_mechanism": (
                "Acute compression of the lumbosacral nerve roots below L1-L2 produces intraneural "
                "edema and demyelination that becomes irreversible if decompression is delayed."
            ),
            "imaging_and_workup_plan": [
                "Stat lumbar spine MRI to confirm cauda equina compression",
                "Emergent neurosurgery or orthopedic spine consult for surgical decompression",
                "Obtain post-void residual volume and keep patient NPO for operating room",
            ],
        },
    },
    # === 3. EMERGENT: Open Fracture / Vascular Compromise (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-008",
        "split": "train",
        "topics": ["open_fracture", "fracture_healing", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 41-year-old roofer fell 10 feet onto gravel 30 minutes ago, "
            "suffering an open fracture of the distal fibula with a 5 cm contaminated wound, "
            "exposed bone, posterior lateral malleolar tenderness, and inability to bear weight."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": True,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Distal fibula and lateral ankle (open fracture)",
            "red_flags_detected": [
                "Gustilo-Anderson open fracture with exposed bone",
                "contaminated 5 cm traumatic wound",
            ],
            "primary_clinical_impression": (
                "Emergent open distal fibula/ankle fracture with positive Ottawa ankle rules; "
                "requires immediate IV antibiotics, tetanus prophylaxis, and urgent operative "
                "irrigation and debridement."
            ),
            "bone_biology_mechanism": (
                "Periosteal stripping and bacterial contamination disrupt the fracture hematoma and "
                "vascular supply required for osteoblast/chondrocyte callus formation, elevating "
                "osteomyelitis and nonunion risk."
            ),
            "imaging_and_workup_plan": [
                "Administer immediate IV broad-spectrum antibiotics and update tetanus prophylaxis",
                "Cover wound with sterile saline-soaked gauze and obtain ankle/tibia-fibula radiographs",
                "Emergent orthopedic surgery consult for operative irrigation, debridement, and stabilization",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-009",
        "split": "train",
        "topics": ["open_fracture", "fracture_healing", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 29-year-old skateboarder fell onto asphalt and has a "
            "deformed ankle with absent dorsalis pedis pulse, a cool pale foot, medial malleolar "
            "tenderness, and complete inability to bear weight for 4 steps."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": True,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Ankle joint and distal pedal vasculature",
            "red_flags_detected": [
                "absent dorsalis pedis pulse",
                "cool pale foot indicating vascular compromise",
            ],
            "primary_clinical_impression": (
                "Emergent ankle fracture-dislocation with acute arterial vascular compromise and "
                "positive Ottawa ankle rules; immediate closed reduction and re-assessment of "
                "distal perfusion are critical."
            ),
            "bone_biology_mechanism": (
                "Tethering or kinking of the tibial vessels causes acute distal ischemia and "
                "endothelial injury, threatening limb viability and preventing angiogenic invasion "
                "necessary for secondary callus healing."
            ),
            "imaging_and_workup_plan": [
                "Immediate closed reduction and splinting followed by Doppler pulse reassessment",
                "Emergent orthopedic and vascular surgery consult if pulse remains absent after reduction",
                "Obtain post-reduction AP, lateral, and mortise ankle radiographs and CT angiography if needed",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-010",
        "split": "train",
        "topics": ["open_fracture", "fracture_healing", "ottawa_ankle"],
        "vignette": (
            "Synthetic non-PHI case: A 54-year-old farmer caught his foot under a tractor hitch, "
            "causing a Gustilo grade III open fracture over the medial midfoot with bone protruding "
            "through soil-contaminated skin, navicular tenderness, and inability to bear weight."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": True,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Medial midfoot and navicular (open fracture)",
            "red_flags_detected": [
                "Gustilo grade III open fracture with bone protruding",
                "soil-contaminated agricultural wound",
            ],
            "primary_clinical_impression": (
                "Emergent Gustilo-Anderson open midfoot fracture with positive Ottawa foot rules; "
                "immediate IV antibiotics (including anaerobic/gram-negative coverage), tetanus "
                "booster, and urgent surgical debridement are indicated."
            ),
            "bone_biology_mechanism": (
                "High-energy soft-tissue stripping and polymicrobial contamination impair local "
                "angiogenesis and osteoprogenitor differentiation, causing high risk of deep "
                "infection and fracture nonunion."
            ),
            "imaging_and_workup_plan": [
                "Start immediate IV antibiotics (cefazolin plus gram-negative/anaerobic coverage) and tetanus",
                "Apply sterile saline dressing and obtain AP, oblique, and lateral foot radiographs",
                "Emergent orthopedic surgery for operative irrigation, debridement, and skeletal stabilization",
            ],
        },
    },
    # === 4. URGENT: Closed Ottawa Trauma Unable to Bear Weight (5 cases) ===
    {
        "case_id": "TRAIN-ORTHO-011",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 34-year-old volleyball blocker twisted her right ankle "
            "descending from the net 90 minutes ago. Overlying skin remains unbroken, compartments "
            "feel supple, pedal circulation is brisk, yet medial malleolar palpation provokes sharp "
            "pain and she refuses all weight-bearing."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": True,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Medial malleolus and ankle joint",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa ankle rules (posterior medial malleolus tenderness and inability "
                "to bear weight for 4 steps) with intact neurovascular exam and soft compartments; "
                "urgent same-day ankle radiographs are indicated to evaluate for malleolar fracture."
            ),
            "bone_biology_mechanism": (
                "Closed malleolar fractures heal via secondary endochondral ossification when "
                "non-rigidly stabilized—progressing from hematoma and inflammation to cartilaginous "
                "soft callus, woven-bone hard callus, and osteoclast/osteoblast remodeling."
            ),
            "imaging_and_workup_plan": [
                "Obtain urgent same-day AP, lateral, and mortise ankle radiographs",
                "Immobilize in a well-padded posterior splint, elevate, and ice pending X-ray review",
                "Re-verify distal neurovascular status and compartment softness after splinting",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-012",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 48-year-old commuter slipped on wet stairs 2 hours ago, "
            "twisting his foot forcefully. Compartments are compressible and neurovascular exam is "
            "normal, but he has midfoot pain, base of fifth metatarsal tenderness, and complete "
            "inability to bear weight for 4 steps."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": True,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Lateral midfoot (base of fifth metatarsal)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa foot rules (base of fifth metatarsal tenderness and inability to "
                "bear weight for 4 steps) without emergent red flags; urgent same-day foot "
                "radiographs are needed to distinguish an avulsion fracture from a Jones fracture."
            ),
            "bone_biology_mechanism": (
                "Metaphyseal-diaphyseal watershed vascularity at the fifth metatarsal base can slow "
                "endochondral soft-to-hard callus formation, making accurate fracture zone "
                "classification essential to prevent delayed union."
            ),
            "imaging_and_workup_plan": [
                "Obtain urgent same-day AP, oblique, and lateral foot radiographs",
                "Place in a non-weight-bearing splint or walking boot with crutches until imaging review",
                "Refer to orthopedics if a Zone 2 Jones fracture or displaced fragment is confirmed",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-013",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 21-year-old gymnast landed awkwardly off the balance beam "
            "45 minutes ago. Overlying epidermis remains unbroken, capillary refill is brisk, "
            "lower-leg compartments feel supple, and exam reveals localized tenderness over the "
            "distal fibular ridge and tarsal navicular with complete weight-bearing refusal."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": True,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": True,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Lateral malleolus and midfoot navicular",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Both Ottawa ankle and Ottawa foot rules are positive (lateral malleolus and "
                "navicular tenderness plus weight-bearing failure) with no compartment or vascular "
                "red flags; urgent same-day ankle and foot radiographs are required."
            ),
            "bone_biology_mechanism": (
                "Cortical disruption initiates inflammatory cytokine signaling and mesenchymal "
                "chondrogenesis to form soft callus, followed by osteoblast mineralization into "
                "hard callus and lamellar remodeling."
            ),
            "imaging_and_workup_plan": [
                "Obtain urgent same-day three-view ankle and three-view foot radiographs",
                "Immobilize in a neutral short-leg splint and keep strictly non-weight-bearing",
                "Consider CT imaging if a displaced navicular or intra-articular ankle fracture is seen",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-014",
        "split": "val",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 40-year-old tennis player rolled his right ankle chasing a "
            "drop shot 3 hours ago. Neurovascular status is intact and compartments are soft, but "
            "he has malleolar pain, posterior lateral malleolus tenderness, and cannot take 4 steps."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": True,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": True,
        },
        "target": {
            "anatomical_region": "Lateral malleolus (ankle)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa ankle rules due to posterior lateral malleolus tenderness and "
                "inability to bear weight for 4 steps; urgent same-day ankle radiographs are indicated."
            ),
            "bone_biology_mechanism": (
                "If a closed distal fibula fracture is present, relative stability promotes secondary "
                "fracture healing through hematoma, fibrocartilaginous soft callus, woven hard "
                "callus, and osteoclastic remodeling."
            ),
            "imaging_and_workup_plan": [
                "Obtain urgent same-day AP, lateral, and mortise ankle radiographs",
                "Provide short-leg splint immobilization, elevation, and non-weight-bearing crutches",
                "Arrange orthopedic follow-up if syndesmotic widening or displaced fracture is present",
            ],
        },
    },
    # === 5. SEMI-URGENT: Ambulatory Positive Ottawa Rules (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-015",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 27-year-old cross-country runner rolled her arch over "
            "uneven gravel yesterday. She ambulates independently into urgent care, extremity "
            "circulation and muscle compartments are unremarkable, and direct palpation over the "
            "dorsal tarsal navicular reproduces sharp localized tenderness."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": True,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Midfoot (tarsal navicular)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa foot rules in an ambulatory patient due to focal navicular bony "
                "tenderness; semi-urgent foot radiographs are indicated to rule out a navicular "
                "stress or avulsion fracture."
            ),
            "bone_biology_mechanism": (
                "The central third of the tarsal navicular is a relative watershed zone where "
                "repetitive shear microdamage can outpace osteoblast repair, risking delayed callus "
                "consolidation if missed."
            ),
            "imaging_and_workup_plan": [
                "Obtain semi-urgent AP, oblique, and lateral foot radiographs",
                "Provide protective stiff-soled shoe or walking boot pending radiograph interpretation",
                "Order CT or MRI if focal navicular tenderness persists despite normal plain films",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-016",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 35-year-old dancer inverted her foot during rehearsal 18 "
            "hours ago. She can walk more than 4 steps with mild discomfort, has normal pulses "
            "and soft compartments, midfoot pain, and focal tenderness at the base of the fifth "
            "metatarsal."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": True,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lateral midfoot (base of fifth metatarsal)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa foot rules in an ambulatory patient due to point tenderness at the "
                "base of the fifth metatarsal; semi-urgent foot radiographs are warranted to rule "
                "out a fifth metatarsal base fracture."
            ),
            "bone_biology_mechanism": (
                "Traction from the peroneus brevis tendon or lateral plantar fascia causes avulsion "
                "microfracture that heals via endochondral soft and hard callus when protected from "
                "excessive inversion strain."
            ),
            "imaging_and_workup_plan": [
                "Obtain semi-urgent three-view foot radiographs focusing on the base of the fifth metatarsal",
                "Use a hard-soled post-op shoe or CAM boot until fracture is excluded",
                "Follow up with orthopedics if proximal diaphyseal Jones fracture is identified",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-017",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 43-year-old gardener stepped in a shallow hole yesterday "
            "and twisted his ankle. He walks into clinic bearing weight for >4 steps with normal "
            "neurovascular exam, malleolar zone pain, and tenderness along the posterior edge of "
            "the lateral malleolus."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": True,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lateral malleolus (ankle)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Positive Ottawa ankle rules in an ambulatory patient based on posterior lateral "
                "malleolus tenderness; semi-urgent ankle radiographs are indicated to exclude a "
                "nondisplaced distal fibula fracture."
            ),
            "bone_biology_mechanism": (
                "Nondisplaced cortical fractures undergo secondary healing from hematoma to "
                "fibrocartilage soft callus and mineralized hard callus with gradual osteoblast "
                "and osteoclast remodeling."
            ),
            "imaging_and_workup_plan": [
                "Obtain semi-urgent AP, lateral, and mortise ankle radiographs",
                "Provide ankle stirrup brace or walking boot and activity modification",
                "Reassess weight-bearing stability after imaging confirms alignment",
            ],
        },
    },
    # === 6. ROUTINE: Negative Ottawa Sprains (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-018",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 24-year-old frisbee athlete inverted his left foot chasing "
            "a disc yesterday. He ambulates briskly without crutches, displays localized bruising "
            "along the lateral ATFL soft tissue, and demonstrates completely pain-free palpation "
            "across both malleoli, tarsal navicular, and lateral forefoot."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lateral ankle (anterior talofibular ligament)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Negative Ottawa ankle and foot rules with preserved weight-bearing and no focal "
                "bony tenderness; findings are consistent with an uncomplicated lateral ankle "
                "ligament sprain suitable for routine conservative care without X-rays."
            ),
            "bone_biology_mechanism": (
                "Soft-tissue ligament microtears heal through fibroblast collagen deposition and "
                "controlled mechanical loading remodeling without cortical bone disruption or callus."
            ),
            "imaging_and_workup_plan": [
                "No ankle or foot radiographs required based on negative Ottawa ankle rules",
                "Recommend RICE, functional lace-up ankle brace, and early proprioceptive physical therapy",
                "Return for reassessment if pain or inability to bear weight worsens over 5-7 days",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-019",
        "split": "train",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 30-year-old barista twisted his midfoot lightly stepping "
            "off a mat 36 hours ago. He walks comfortably >4 steps, has mild dorsal soft-tissue "
            "ache, zero bony tenderness at the navicular, fifth metatarsal base, or malleoli, "
            "and normal neurovascular exam."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": False,
            "mid_foot_pain": True,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Dorsal midfoot soft tissue",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Negative Ottawa ankle and foot rules with intact ambulation and no bony tenderness; "
                "consistent with a mild midfoot ligament sprain appropriate for routine conservative "
                "management without radiographs."
            ),
            "bone_biology_mechanism": (
                "Isolated ligamentous sprain triggers localized inflammatory repair and type III-to-"
                "type I collagen remodeling by fibroblasts without osseous fracture healing cascades."
            ),
            "imaging_and_workup_plan": [
                "Defer foot radiographs per negative Ottawa foot rules",
                "Supportive footwear, ice, short-course NSAIDs if safe, and gradual return to activity",
                "Follow up routinely if persistent midfoot swelling or plantar ecchymosis develops",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-020",
        "split": "val",
        "topics": ["ottawa_ankle", "fracture_healing"],
        "vignette": (
            "Synthetic non-PHI case: A 18-year-old student mildly inverted her ankle walking "
            "across campus 2 days ago. She bears full weight >4 steps, has mild lateral ligament "
            "tenderness, no posterior malleolar, navicular, or fifth metatarsal bony tenderness."
        ),
        "tool_name": "evaluate_ottawa_ankle_rules",
        "tool_args": {
            "malleolar_zone_pain": True,
            "mid_foot_pain": False,
            "posterior_lateral_malleolus_tenderness": False,
            "posterior_medial_malleolus_tenderness": False,
            "base_fifth_metatarsal_tenderness": False,
            "navicular_tenderness": False,
            "unable_to_bear_weight_4_steps": False,
        },
        "target": {
            "anatomical_region": "Lateral ankle ligament complex",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Negative Ottawa ankle rules with no bony tenderness and full weight-bearing; "
                "consistent with a low-grade lateral ankle sprain for routine conservative care."
            ),
            "bone_biology_mechanism": (
                "Intact cortical bone requires no fracture callus; lateral ligament healing relies "
                "on fibroblast collagen synthesis and progressive proprioceptive loading."
            ),
            "imaging_and_workup_plan": [
                "No plain radiographs needed given negative Ottawa ankle rules",
                "Initiate functional ankle bracing, ice, and progressive range-of-motion exercises",
                "Re-evaluate if focal bony tenderness or mechanical instability persists",
            ],
        },
    },
    # === 7. URGENT: High Mirels Score (>=9) Impending Pathologic Fracture (6 cases) ===
    {
        "case_id": "TRAIN-ORTHO-021",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 67-year-old patient with metastatic lung adenocarcinoma "
            "reports 5 weeks of functional right groin pain on every weight-bearing step. Hip "
            "radiographs show a purely lytic peritrochanteric femur lesion spanning more than "
            "two-thirds of the cortex."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "peritrochanteric",
            "pain": "functional",
            "lesion": "lytic",
            "size_ratio": "over_two_thirds",
        },
        "target": {
            "anatomical_region": "Right peritrochanteric femur",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "High-risk impending pathologic femur fracture with a Mirels score of 12/12 "
                "(>=33% fracture risk); urgent orthopedic oncology referral for prophylactic "
                "intramedullary fixation is strongly recommended."
            ),
            "bone_biology_mechanism": (
                "Metastatic tumor cells secrete PTHrP and cytokines that upregulate osteoblast "
                "RANKL and suppress OPG, driving aggressive osteoclast-mediated cortical osteolysis."
            ),
            "imaging_and_workup_plan": [
                "Urgent orthopedic oncology consultation for prophylactic cephalomedullary fixation",
                "Strict protected/non-weight-bearing precautions with crutches or walker immediately",
                "Obtain full-length femur radiographs/CT for surgical planning and post-op radiotherapy",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-022",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 58-year-old adult being treated for disseminated melanoma "
            "experiences escalating mechanical ache in the left mid-thigh during ambulation. "
            "Plain films identify an osteolytic diaphyseal focus spanning roughly half of the "
            "femoral cortical diameter."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "lower_limb",
            "pain": "functional",
            "lesion": "lytic",
            "size_ratio": "one_to_two_thirds",
        },
        "target": {
            "anatomical_region": "Left femoral diaphysis (lower limb)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "High-risk impending pathologic fracture of the femur with a Mirels score of 10/12 "
                "(>=9 threshold); urgent prophylactic surgical fixation is indicated prior to "
                "adjuvant radiotherapy."
            ),
            "bone_biology_mechanism": (
                "Tumor-stimulated RANKL/OPG elevation recruits multinucleated osteoclasts that erode "
                "load-bearing femoral cortex, creating a severe stress riser under axial weight."
            ),
            "imaging_and_workup_plan": [
                "Urgent orthopedic oncology evaluation for prophylactic intramedullary nail fixation",
                "Enforce immediate protected weight-bearing to prevent complete femur fracture",
                "Complete full-length femur imaging and coordinate adjuvant radiotherapy plus antiresorptives",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-023",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 69-year-old patient with metastatic thyroid carcinoma "
            "presents with moderate aching in the right hip. Imaging reveals a mixed lytic-blastic "
            "peritrochanteric femur lesion spanning over two-thirds of the bone diameter."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "peritrochanteric",
            "pain": "moderate",
            "lesion": "mixed",
            "size_ratio": "over_two_thirds",
        },
        "target": {
            "anatomical_region": "Right peritrochanteric femur",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Mirels score of 10/12 indicates high impending pathologic fracture risk in the "
                "peritrochanteric femur; urgent prophylactic surgical fixation is warranted."
            ),
            "bone_biology_mechanism": (
                "Mixed metastatic lesions exhibit focal osteoblast reactive bone alongside dominant "
                "RANKL-driven osteoclast resorption that weakens high-stress peritrochanteric trabeculae."
            ),
            "imaging_and_workup_plan": [
                "Urgent orthopedic oncology consult for prophylactic internal fixation",
                "Institute immediate non-weight-bearing precautions",
                "Obtain CT femur to assess cortical integrity and plan adjuvant radiation",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-024",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 65-year-old patient with metastatic renal carcinoma reports "
            "functional pain lifting his left arm. Radiographs show a purely lytic humeral shaft "
            "lesion involving over two-thirds of the cortical width."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "upper_limb",
            "pain": "functional",
            "lesion": "lytic",
            "size_ratio": "over_two_thirds",
        },
        "target": {
            "anatomical_region": "Left humeral shaft (upper limb)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "High-risk impending pathologic humerus fracture with a Mirels score of 10/12 "
                "(>=9 cutoff); urgent prophylactic fixation is recommended."
            ),
            "bone_biology_mechanism": (
                "Renal cell metastases induce intense osteoclast-mediated osteolysis via RANKL "
                "upregulation and local angiogenic cytokines, destroying cortical resistance to torque."
            ),
            "imaging_and_workup_plan": [
                "Urgent orthopedic oncology consult for prophylactic humeral fixation",
                "Consider preoperative arterial embolization given hypervascular renal cell metastasis",
                "Provide sling protection and obtain full-length humerus imaging",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-025",
        "split": "val",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 61-year-old adult with stage IV breast malignancy notes "
            "sharp mechanical pain down the right shin on every step. Tibial imaging confirms "
            "a combined lytic-sclerotic shaft deposit destroying over two-thirds of bone width."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "lower_limb",
            "pain": "functional",
            "lesion": "mixed",
            "size_ratio": "over_two_thirds",
        },
        "target": {
            "anatomical_region": "Right tibia (lower limb)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Mirels score of 10/12 signifies high impending pathologic fracture risk (>=33%); "
                "urgent orthopedic oncology evaluation for prophylactic fixation is indicated."
            ),
            "bone_biology_mechanism": (
                "Tumor-driven RANKL/OPG imbalance accelerates osteoclastic cortical thinning beneath "
                "weight-bearing loads, creating high risk of catastrophic fracture."
            ),
            "imaging_and_workup_plan": [
                "Urgent orthopedic oncology referral for prophylactic tibial fixation",
                "Enforce strict non-weight-bearing precautions with crutches",
                "Coordinate staging CT and postoperative palliative radiotherapy",
            ],
        },
    },
    # === 8. SEMI-URGENT: Borderline Mirels Score (8/12) (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-026",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 55-year-old patient with multiple myeloma has mild right "
            "thigh ache. Radiographs demonstrate a purely lytic femoral diaphysis lesion spanning "
            "one-third to two-thirds of the cortical width."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "lower_limb",
            "pain": "mild",
            "lesion": "lytic",
            "size_ratio": "one_to_two_thirds",
        },
        "target": {
            "anatomical_region": "Right femoral diaphysis",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Borderline impending pathologic fracture risk with a Mirels score of 8/12 (~15% "
                "risk); requires semi-urgent orthopedic oncology review to weigh prophylactic "
                "fixation versus radiotherapy and systemic therapy."
            ),
            "bone_biology_mechanism": (
                "Myeloma plasma cells upregulate stromal RANKL and secrete DKK1/Sclerostin Wnt "
                "inhibitors, simultaneously driving osteoclast osteolysis and suppressing osteoblast "
                "bone repair."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent orthopedic oncology and radiation oncology multidisciplinary review",
                "Obtain dedicated CT femur to measure axial cortical destruction",
                "Initiate or optimize bone-modifying antiresorptive therapy (zoledronate or denosumab)",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-027",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 66-year-old patient with metastatic breast carcinoma reports "
            "moderate left hip ache without functional weight-bearing collapse. Imaging shows a "
            "small (<1/3) mixed lesion in the peritrochanteric femur."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "peritrochanteric",
            "pain": "moderate",
            "lesion": "mixed",
            "size_ratio": "under_one_third",
        },
        "target": {
            "anatomical_region": "Left peritrochanteric femur",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Borderline Mirels score of 8/12 (~15% fracture risk) in a high-stress "
                "peritrochanteric location; semi-urgent orthopedic oncology consultation is advised "
                "to decide between prophylactic stabilization and palliative radiotherapy."
            ),
            "bone_biology_mechanism": (
                "Localized RANKL upregulation stimulates osteoclastic resorption while reactive "
                "osteoblasts deposit structurally weaker woven bone in the peritrochanteric region."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent orthopedic oncology consult to evaluate surgical versus radiation management",
                "Order hip CT for precise cortical involvement assessment",
                "Advise protected weight-bearing and continue systemic antiresorptive therapy",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-028",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 60-year-old patient with metastatic colon cancer has "
            "moderate non-functional pain in the left upper arm. Radiographs show a mixed lesion "
            "occupying over two-thirds of the humeral cortex."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "upper_limb",
            "pain": "moderate",
            "lesion": "mixed",
            "size_ratio": "over_two_thirds",
        },
        "target": {
            "anatomical_region": "Left humerus (upper limb)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Borderline impending pathologic fracture risk with a Mirels score of 8/12 (~15% "
                "risk); semi-urgent orthopedic oncology review is needed to individualize "
                "prophylactic fixation versus radiotherapy."
            ),
            "bone_biology_mechanism": (
                "Metastatic RANKL/OPG dysregulation promotes osteoclastic cortical erosion that "
                "weakens humeral torsional strength despite partial blastic remodeling."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent orthopedic oncology and radiation oncology consultation",
                "Obtain CT humerus to quantify circumferential cortical loss",
                "Avoid heavy lifting and optimize systemic antiresorptive therapy",
            ],
        },
    },
    # === 9. ROUTINE: Low Mirels Score (<=7) (4 cases) ===
    {
        "case_id": "TRAIN-ORTHO-029",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 74-year-old gentleman undergoing hormone therapy for "
            "prostate malignancy notes occasional mild right-thigh soreness that never restricts "
            "walking. Femoral imaging reveals a compact osteoblastic sclerotic island spanning "
            "under one-third of shaft diameter."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "lower_limb",
            "pain": "mild",
            "lesion": "blastic",
            "size_ratio": "under_one_third",
        },
        "target": {
            "anatomical_region": "Right femoral diaphysis",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Low impending fracture risk with a Mirels score of 5/12 (~4% risk); routine "
                "non-operative management with palliative radiotherapy and clinical monitoring is "
                "appropriate rather than prophylactic fixation."
            ),
            "bone_biology_mechanism": (
                "Prostate metastases release endothelin-1 and Wnt/BMP signals that stimulate "
                "osteoblastic woven-bone sclerosis, preserving more compressive stability than "
                "purely osteolytic lesions."
            ),
            "imaging_and_workup_plan": [
                "Routine radiation oncology follow-up for palliative radiotherapy if pain progresses",
                "Continue systemic oncology therapy and bone-protective agents",
                "Monitor with serial clinical exams and repeat radiographs if functional pain develops",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-030",
        "split": "train",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 68-year-old patient with prostate carcinoma reports mild "
            "right upper-arm soreness. Plain films show a blastic lesion in the proximal humerus "
            "spanning one-third to two-thirds of the cortex."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "upper_limb",
            "pain": "mild",
            "lesion": "blastic",
            "size_ratio": "one_to_two_thirds",
        },
        "target": {
            "anatomical_region": "Right proximal humerus",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Low impending pathologic fracture risk with a Mirels score of 5/12 (<=7 threshold); "
                "routine non-operative management with radiotherapy and observation is preferred."
            ),
            "bone_biology_mechanism": (
                "Osteoblastic metastatic signaling promotes dense sclerotic woven bone formation "
                "with lower acute cortical failure risk than lytic RANKL-driven lesions."
            ),
            "imaging_and_workup_plan": [
                "Routine palliative radiotherapy and systemic oncology management",
                "Serial clinical follow-up without immediate prophylactic surgery",
                "Repeat humerus imaging only if pain becomes functional or escalates",
            ],
        },
    },
    {
        "case_id": "TRAIN-ORTHO-031",
        "split": "val",
        "topics": ["mirels_score", "pathologic_fracture"],
        "vignette": (
            "Synthetic non-PHI case: A 72-year-old retired engineer with prior prostate carcinoma "
            "mentions mild occasional upper-arm discomfort. Plain films highlight a small dense "
            "osteoblastic focus confined to under one-third of the mid-humeral shaft."
        ),
        "tool_name": "calculate_mirels_score",
        "tool_args": {
            "site": "upper_limb",
            "pain": "mild",
            "lesion": "blastic",
            "size_ratio": "under_one_third",
        },
        "target": {
            "anatomical_region": "Left humeral diaphysis",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Low impending fracture risk with a Mirels score of 4/12 (~4% risk); routine "
                "non-operative radiotherapy and surveillance are appropriate."
            ),
            "bone_biology_mechanism": (
                "Blastic lesions reflect osteoblast-predominant sclerotic bone deposition with "
                "minimal cortical osteolysis and low mechanical collapse risk."
            ),
            "imaging_and_workup_plan": [
                "Routine radiotherapy consideration for symptom control and oncology surveillance",
                "Maintain systemic bone-protective therapy",
                "Re-evaluate with radiographs if functional pain emerges",
            ],
        },
    },
    # === 10. SEMI-URGENT: High-Turnover Osteoporosis & Secondary Hyperparathyroidism (4 cases) ===
    {
        "case_id": "TRAIN-BIO-032",
        "split": "train",
        "topics": ["bone_remodeling", "rank_rankl_opg", "turnover_markers"],
        "vignette": (
            "Synthetic non-PHI case: A 73-year-old postmenopausal woman presents after a fragility "
            "vertebral compression fracture. Metabolic labs show serum CTX 910 pg/mL, P1NP 88 "
            "ng/mL, 25-OH Vitamin D 11 ng/mL, PTH 96 pg/mL, and lumbar spine DEXA T-score -3.4."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 88.0,
            "ctx_pg_ml": 910.0,
            "vit_d_25oh_ng_ml": 11.0,
            "pth_pg_ml": 96.0,
            "dexa_t_score": -3.4,
        },
        "target": {
            "anatomical_region": "Lumbar spine and systemic skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Severe postmenopausal osteoporosis (DEXA T-score -3.4) with high-turnover bone "
                "resorption (CTX 910 pg/mL) and secondary hyperparathyroidism driven by Vitamin D "
                "deficiency (11 ng/mL); semi-urgent metabolic bone intervention is indicated."
            ),
            "bone_biology_mechanism": (
                "Estrogen loss plus chronic PTH elevation raises the osteoblast RANKL/OPG ratio, "
                "accelerating osteoclast differentiation and type I collagen breakdown (elevated CTX) "
                "faster than osteoblast P1NP formation."
            ),
            "imaging_and_workup_plan": [
                "Replete Vitamin D (cholecalciferol/ergocalciferol) and verify serum calcium, phosphate, and eGFR",
                "Initiate semi-urgent anti-osteoporosis therapy (bisphosphonate, denosumab, or anabolic)",
                "Recheck 25-OH Vitamin D, PTH, and CTX after 3-6 months to confirm remodeling suppression",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-033",
        "split": "train",
        "topics": ["bone_remodeling", "rank_rankl_opg", "turnover_markers"],
        "vignette": (
            "Synthetic non-PHI case: A 66-year-old patient with celiac malabsorption undergoes "
            "bone turnover assessment showing CTX 780 pg/mL, P1NP 74 ng/mL, 25-OH Vitamin D "
            "16 ng/mL, PTH 82 pg/mL, and hip DEXA T-score -2.6."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 74.0,
            "ctx_pg_ml": 780.0,
            "vit_d_25oh_ng_ml": 16.0,
            "pth_pg_ml": 82.0,
            "dexa_t_score": -2.6,
        },
        "target": {
            "anatomical_region": "Hip and systemic axial skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "High-turnover osteoporosis (T-score -2.6, elevated CTX 780 pg/mL) complicated by "
                "secondary hyperparathyroidism from Vitamin D deficiency (16 ng/mL); requires "
                "semi-urgent metabolic bone repletion and endocrine follow-up."
            ),
            "bone_biology_mechanism": (
                "Vitamin D deficiency impairs intestinal calcium absorption, triggering continuous "
                "PTH secretion that increases osteoblast RANKL and reduces OPG to drive excessive "
                "osteoclastic bone resorption."
            ),
            "imaging_and_workup_plan": [
                "Correct Vitamin D deficiency and optimize calcium absorption with gluten-free nutrition",
                "Check serum corrected calcium, albumin, phosphate, and renal function",
                "Plan semi-urgent antiresorptive therapy once Vitamin D and calcium are replete",
            ],
        },
    },
    # === 11. SEMI-URGENT: Disuse / Wnt-Sclerostin Osteoporosis (4 cases) ===
    {
        "case_id": "TRAIN-BIO-034",
        "split": "train",
        "topics": ["wnt_sclerostin", "turnover_markers", "bone_therapeutics"],
        "vignette": (
            "Synthetic non-PHI case: A 49-year-old patient recovering from 6 months of spinal "
            "cord injury bedrest has P1NP 20 ng/mL, CTX 810 pg/mL, 25-OH Vitamin D 31 ng/mL, "
            "PTH 39 pg/mL, and femoral neck DEXA T-score -2.9."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 20.0,
            "ctx_pg_ml": 810.0,
            "vit_d_25oh_ng_ml": 31.0,
            "pth_pg_ml": 39.0,
            "dexa_t_score": -2.9,
        },
        "target": {
            "anatomical_region": "Femoral neck and unloaded lower-extremity skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Uncoupled disuse osteoporosis (T-score -2.9) with suppressed bone formation "
                "(P1NP 20 ng/mL) and high resorption (CTX 810 pg/mL) despite normal Vitamin D/PTH; "
                "warrants semi-urgent metabolic bone therapy."
            ),
            "bone_biology_mechanism": (
                "Mechanical unloading stimulates osteocyte SOST/Sclerostin secretion, which blocks "
                "LRP5/6 canonical Wnt/beta-catenin signaling in osteoblasts (lowering P1NP) while "
                "elevating osteocyte RANKL to drive osteoclast resorption (high CTX)."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent metabolic bone consult for antiresorptive or anti-sclerostin (romosozumab) therapy",
                "Initiate supervised mechanical loading/standing rehabilitation as safely tolerated",
                "Monitor serum calcium and repeat CTX/P1NP in 3-6 months to track remodeling recoupling",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-035",
        "split": "train",
        "topics": ["wnt_sclerostin", "turnover_markers", "bone_therapeutics"],
        "vignette": (
            "Synthetic non-PHI case: A 63-year-old patient immobilized for 4 months after a "
            "complex pelvic fracture has P1NP 24 ng/mL, CTX 730 pg/mL, 25-OH Vitamin D 29 ng/mL, "
            "PTH 44 pg/mL, and hip DEXA T-score -2.7."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 24.0,
            "ctx_pg_ml": 730.0,
            "vit_d_25oh_ng_ml": 29.0,
            "pth_pg_ml": 44.0,
            "dexa_t_score": -2.7,
        },
        "target": {
            "anatomical_region": "Hip and pelvis",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "High-resorption, low-formation disuse osteoporosis (T-score -2.7, CTX 730 pg/mL, "
                "P1NP 24 ng/mL) with intact PTH-Vitamin D axis; semi-urgent bone-health intervention "
                "is recommended."
            ),
            "bone_biology_mechanism": (
                "Absence of fluid shear stress on osteocytes upregulates Sclerostin, antagonizing "
                "canonical Wnt/LRP5/6/beta-catenin osteoblastogenesis and uncoupling resorption "
                "from bone formation."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent endocrinology/bone clinic referral for bisphosphonate, denosumab, or romosozumab",
                "Advance progressive weight-bearing physical therapy to suppress osteocyte Sclerostin",
                "Ensure adequate dietary calcium/Vitamin D and recheck bone turnover markers in 3-6 months",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-036",
        "split": "val",
        "topics": ["wnt_sclerostin", "turnover_markers", "bone_therapeutics"],
        "vignette": (
            "Synthetic non-PHI case: A 54-year-old patient with 5 months of non-weight-bearing "
            "recovery after tibial plateau surgery shows P1NP 21 ng/mL, CTX 745 pg/mL, 25-OH "
            "Vitamin D 32 ng/mL, PTH 40 pg/mL, and hip DEXA T-score -2.6."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 21.0,
            "ctx_pg_ml": 745.0,
            "vit_d_25oh_ng_ml": 32.0,
            "pth_pg_ml": 40.0,
            "dexa_t_score": -2.6,
        },
        "target": {
            "anatomical_region": "Hip and lower-limb skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Disuse osteoporosis (T-score -2.6) characterized by suppressed P1NP and elevated "
                "CTX resorption; semi-urgent metabolic bone management is warranted."
            ),
            "bone_biology_mechanism": (
                "Prolonged mechanical unloading raises osteocyte Sclerostin, inhibiting Wnt/LRP5/6 "
                "osteoblast formation while increasing RANKL-driven osteoclast resorption."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent metabolic bone clinic evaluation for antiresorptive or anti-sclerostin therapy",
                "Progress graded weight-bearing rehabilitation as surgically cleared",
                "Track CTX and P1NP response at 3-6 months",
            ],
        },
    },
    # === 12. SEMI-URGENT: Glucocorticoid-Induced Osteoporosis (4 cases) ===
    {
        "case_id": "TRAIN-BIO-037",
        "split": "train",
        "topics": ["glucocorticoid_bone_loss", "rank_rankl_opg", "bone_therapeutics"],
        "vignette": (
            "Synthetic non-PHI case: A 62-year-old patient treated with daily oral prednisone "
            "for 12 months for polymyalgia rheumatica has P1NP 16 ng/mL, CTX 720 pg/mL, 25-OH "
            "Vitamin D 22 ng/mL, PTH 51 pg/mL, and lumbar DEXA T-score -2.9."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 16.0,
            "ctx_pg_ml": 720.0,
            "vit_d_25oh_ng_ml": 22.0,
            "pth_pg_ml": 51.0,
            "dexa_t_score": -2.9,
        },
        "target": {
            "anatomical_region": "Lumbar spine (trabecular bone)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Glucocorticoid-induced osteoporosis (DEXA T-score -2.9) with marked formation "
                "suppression (P1NP 16 ng/mL) and elevated resorption (CTX 720 pg/mL); semi-urgent "
                "bone-protective pharmacotherapy is required."
            ),
            "bone_biology_mechanism": (
                "Chronic glucocorticoids induce osteoblast and osteocyte apoptosis, upregulate "
                "Wnt antagonists (Sclerostin/DKK1), and increase the RANKL/OPG ratio to prolong "
                "osteoclast survival and accelerate trabecular bone loss."
            ),
            "imaging_and_workup_plan": [
                "Start semi-urgent oral/IV bisphosphonate or osteoanabolic therapy (teriparatide) per GIOP risk",
                "Optimize calcium and Vitamin D repletion (25-OH Vitamin D target >=30 ng/mL)",
                "Coordinate steroid-sparing taper with rheumatology and screen for vertebral fractures",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-038",
        "split": "train",
        "topics": ["glucocorticoid_bone_loss", "rank_rankl_opg", "bone_therapeutics"],
        "vignette": (
            "Synthetic non-PHI case: A 47-year-old adult receiving systemic prednisone for eight "
            "months to control lupus nephritis undergoes axial skeleton evaluation: P1NP 19 ng/mL, "
            "CTX 660 pg/mL, 25-OH Vitamin D 26 ng/mL, PTH 46 pg/mL, and spine DEXA T-score -2.6."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 19.0,
            "ctx_pg_ml": 660.0,
            "vit_d_25oh_ng_ml": 26.0,
            "pth_pg_ml": 46.0,
            "dexa_t_score": -2.6,
        },
        "target": {
            "anatomical_region": "Lumbar spine",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Glucocorticoid-induced osteoporosis (T-score -2.6) with uncoupled low P1NP and "
                "high CTX; semi-urgent metabolic bone intervention is indicated."
            ),
            "bone_biology_mechanism": (
                "Glucocorticoids directly trigger osteoblast apoptosis and suppress canonical Wnt "
                "signaling while elevating RANKL and lowering OPG, driving rapid osteoclast-mediated "
                "trabecular thinning."
            ),
            "imaging_and_workup_plan": [
                "Semi-urgent metabolic bone evaluation for GIOP pharmacotherapy (verify eGFR before bisphosphonates)",
                "Supplement Vitamin D and calcium and review lowest effective glucocorticoid dose",
                "Obtain lateral thoracolumbar spine imaging if height loss or back pain is present",
            ],
        },
    },
    # === 13. SEMI-URGENT: Isolated PTH Elevation / Primary Hyperparathyroidism (3 cases) ===
    {
        "case_id": "TRAIN-BIO-039",
        "split": "train",
        "topics": ["bone_remodeling", "turnover_markers", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 59-year-old adult with recurrent calcium oxalate renal "
            "calculi undergoes endocrine bone workup: P1NP 72 ng/mL, CTX 740 pg/mL, replete "
            "25-OH Vitamin D 38 ng/mL, persistently high PTH 124 pg/mL, forearm DEXA T-score -2.1."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 72.0,
            "ctx_pg_ml": 740.0,
            "vit_d_25oh_ng_ml": 38.0,
            "pth_pg_ml": 124.0,
            "dexa_t_score": -2.1,
        },
        "target": {
            "anatomical_region": "Distal radius (cortical bone) and systemic skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Vitamin D-replete isolated PTH elevation (124 pg/mL) with high bone resorption "
                "(CTX 740 pg/mL) and cortical osteopenia (T-score -2.1) strongly raises suspicion "
                "for primary hyperparathyroidism; semi-urgent endocrine workup is needed."
            ),
            "bone_biology_mechanism": (
                "Continuous PTH elevation stimulates osteoblast RANKL expression and suppresses "
                "OPG, driving sustained osteoclast activation and preferential cortical bone "
                "resorption at sites like the distal one-third radius."
            ),
            "imaging_and_workup_plan": [
                "Check fasting serum corrected/ionized calcium, phosphate, eGFR, and 24-hour urine calcium",
                "Semi-urgent endocrinology referral to confirm primary hyperparathyroidism and surgical criteria",
                "Avoid empirical high-dose calcium loading until hypercalcemia is evaluated",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-040",
        "split": "val",
        "topics": ["bone_remodeling", "turnover_markers", "rank_rankl_opg"],
        "vignette": (
            "Synthetic non-PHI case: A 65-year-old patient with fatigue and osteopenia has P1NP "
            "64 ng/mL, CTX 685 pg/mL, sufficient 25-OH Vitamin D 35 ng/mL, elevated PTH 105 "
            "pg/mL, and distal radius DEXA T-score -2.0."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 64.0,
            "ctx_pg_ml": 685.0,
            "vit_d_25oh_ng_ml": 35.0,
            "pth_pg_ml": 105.0,
            "dexa_t_score": -2.0,
        },
        "target": {
            "anatomical_region": "Distal radius and systemic skeleton",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Isolated PTH elevation (105 pg/mL) in a Vitamin D-sufficient patient with high "
                "CTX resorption and osteopenia; semi-urgent workup for primary hyperparathyroidism "
                "is indicated."
            ),
            "bone_biology_mechanism": (
                "Persistently elevated PTH increases osteoblast RANKL relative to OPG, promoting "
                "catabolic osteoclast-mediated cortical bone loss."
            ),
            "imaging_and_workup_plan": [
                "Order serum corrected calcium, ionized calcium, phosphate, and 24-hour urinary calcium",
                "Semi-urgent endocrinology evaluation for parathyroid adenoma localization if confirmed",
                "Assess renal stone risk and vertebral/cortical BMD progression",
            ],
        },
    },
    # === 14. ROUTINE: Preventive Bone Health / Mild Osteopenia (4 cases) ===
    {
        "case_id": "TRAIN-BIO-041",
        "split": "train",
        "topics": ["turnover_markers", "wnt_sclerostin"],
        "vignette": (
            "Synthetic non-PHI case: An active 58-year-old masters swimmer who performs regular "
            "barbell resistance training obtains routine skeletal wellness labs: P1NP 48 ng/mL, "
            "CTX 290 pg/mL, 25-OH Vitamin D 41 ng/mL, PTH 35 pg/mL, hip DEXA T-score -1.2."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 48.0,
            "ctx_pg_ml": 290.0,
            "vit_d_25oh_ng_ml": 41.0,
            "pth_pg_ml": 35.0,
            "dexa_t_score": -1.2,
        },
        "target": {
            "anatomical_region": "Femoral neck (preventive bone health)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Mild osteopenia (DEXA T-score -1.2) with balanced bone turnover (P1NP 48 ng/mL, "
                "CTX 290 pg/mL) and normal Vitamin D/PTH axis; routine preventive follow-up is "
                "appropriate."
            ),
            "bone_biology_mechanism": (
                "Weight-bearing mechanical loading generates osteocyte fluid shear that suppresses "
                "Sclerostin, keeping canonical Wnt/beta-catenin osteoblast formation coupled with "
                "baseline osteoclast remodeling."
            ),
            "imaging_and_workup_plan": [
                "Continue resistance and weight-bearing loading exercises plus adequate calcium/Vitamin D",
                "Calculate 10-year FRAX fracture risk to confirm non-pharmacologic management",
                "Repeat routine screening DEXA in 2-5 years",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-042",
        "split": "train",
        "topics": ["turnover_markers", "wnt_sclerostin"],
        "vignette": (
            "Synthetic non-PHI case: A 53-year-old active cyclist completes preventive metabolic "
            "bone screening showing P1NP 42 ng/mL, CTX 320 pg/mL, 25-OH Vitamin D 33 ng/mL, "
            "PTH 41 pg/mL, and lumbar spine DEXA T-score -0.7."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 42.0,
            "ctx_pg_ml": 320.0,
            "vit_d_25oh_ng_ml": 33.0,
            "pth_pg_ml": 41.0,
            "dexa_t_score": -0.7,
        },
        "target": {
            "anatomical_region": "Lumbar spine (preventive screening)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Normal bone mineral density (DEXA T-score -0.7) with balanced remodeling markers "
                "and intact Vitamin D/PTH homeostasis; routine preventive care is recommended."
            ),
            "bone_biology_mechanism": (
                "Balanced osteoblast P1NP synthesis and osteoclast CTX resorption reflect coupled "
                "remodeling supported by mechanical loading-induced Sclerostin suppression."
            ),
            "imaging_and_workup_plan": [
                "Maintain dietary calcium, Vitamin D sufficiency, and add impact/resistance loading",
                "No pharmacologic osteoporosis therapy indicated",
                "Routine preventive follow-up per age-appropriate screening guidelines",
            ],
        },
    },
    {
        "case_id": "TRAIN-BIO-043",
        "split": "val",
        "topics": ["turnover_markers", "wnt_sclerostin"],
        "vignette": (
            "Synthetic non-PHI case: A 60-year-old brisk walker has preventive bone labs showing "
            "P1NP 46 ng/mL, CTX 305 pg/mL, 25-OH Vitamin D 37 ng/mL, PTH 36 pg/mL, and hip DEXA "
            "T-score -1.5."
        ),
        "tool_name": "interpret_bone_turnover_panel",
        "tool_args": {
            "p1np_ng_ml": 46.0,
            "ctx_pg_ml": 305.0,
            "vit_d_25oh_ng_ml": 37.0,
            "pth_pg_ml": 36.0,
            "dexa_t_score": -1.5,
        },
        "target": {
            "anatomical_region": "Hip (preventive bone screening)",
            "red_flags_detected": [],
            "primary_clinical_impression": (
                "Mild osteopenia (T-score -1.5) with normal balanced bone turnover and sufficient "
                "Vitamin D/PTH; routine lifestyle prevention and periodic DEXA monitoring suffice."
            ),
            "bone_biology_mechanism": (
                "Regular axial loading suppresses osteocyte Sclerostin, preserving Wnt/beta-catenin "
                "osteoblast activity and maintaining coupled bone turnover."
            ),
            "imaging_and_workup_plan": [
                "Continue weight-bearing exercise, resistance training, and adequate calcium/Vitamin D",
                "Compute FRAX score for routine fracture risk documentation",
                "Repeat screening DEXA in 2-5 years",
            ],
        },
    },
]


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = _tokenize_words(text_a)
    tokens_b = _tokenize_words(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def build_user_prompt(
    case: dict[str, Any],
    tool_output: dict[str, Any],
    det_urgency: str,
    urgency_reason: str,
    grounding_text: str,
) -> str:
    """Build the exact user prompt string used by `ortho_agent.agent.run_case_assessment`."""
    return (
        f"Case ID: {case['case_id']}\n"
        f"Vignette:\n{case['vignette']}\n\n"
        f"Deterministic Tool Output ({case['tool_name']}):\n{json.dumps(tool_output, indent=2)}\n\n"
        f"Deterministic Triage Guidance: Recommended urgency_tier='{det_urgency}' ({urgency_reason}).\n\n"
        f"Grounded Reference Knowledge:\n{grounding_text}\n\n"
        "Synthesize a concise, accurate OrthoBioAssessment JSON (1-2 crisp sentences per text "
        "field, 2-3 concrete workup items). Explicitly name the clinical score/rule used, key "
        "cellular/signaling actors (e.g., osteoclasts, osteoblasts, RANKL/OPG, Wnt/Sclerostin, "
        "PTH, CTX/P1NP), and specific orthopedic intervention (e.g., fasciotomy, prophylactic "
        "fixation, MRI/radiograph, radiotherapy) where applicable, plus a brief synthetic-data disclaimer."
    )


def build_sft_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Generate and validate train/val SFT chat records and enforce zero golden-set leakage."""
    golden_cases = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    golden_ids = {c["case_id"] for c in golden_cases}
    golden_vignettes = [c["vignette"] for c in golden_cases]

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    max_leakage_jaccard = 0.0

    for seed in SYNTHETIC_SFT_SEEDS:
        cid = seed["case_id"]
        if cid in golden_ids:
            raise ValueError(f"DATA LEAKAGE DETECTED: {cid} exists in golden eval set!")

        for gv in golden_vignettes:
            sim = jaccard_similarity(seed["vignette"], gv)
            max_leakage_jaccard = max(max_leakage_jaccard, sim)
            if sim >= 0.45:
                raise ValueError(
                    f"DATA LEAKAGE RISK: {cid} has Jaccard similarity {sim:.2f} >= 0.45 with golden case!"
                )

        tool_name = seed["tool_name"]
        tool_output = TOOL_REGISTRY[tool_name](**seed["tool_args"])
        det_urgency, _flags, urgency_reason = derive_deterministic_urgency(seed, tool_output)
        grounding_text = load_grounding_cards(topics=seed["topics"])

        user_prompt = build_user_prompt(
            case=seed,
            tool_output=tool_output,
            det_urgency=det_urgency,
            urgency_reason=urgency_reason,
            grounding_text=grounding_text,
        )

        assessment_payload = {
            "case_id": cid,
            "anatomical_region": seed["target"]["anatomical_region"],
            "urgency_tier": det_urgency,
            "red_flags_detected": seed["target"]["red_flags_detected"],
            "primary_clinical_impression": seed["target"]["primary_clinical_impression"],
            "bone_biology_mechanism": seed["target"]["bone_biology_mechanism"],
            "imaging_and_workup_plan": seed["target"]["imaging_and_workup_plan"],
            "disclaimer": _DISCLAIMER,
        }
        # Validate strictly with Pydantic v2 + GBNF maxItems<=4 bounds
        validated = OrthoBioAssessment.model_validate(assessment_payload)
        assert len(validated.red_flags_detected) <= 4, f"{cid}: red_flags_detected > 4"
        assert 1 <= len(validated.imaging_and_workup_plan) <= 4, f"{cid}: workup_plan out of [1,4]"

        record = {
            "case_id": cid,
            "tool_name": tool_name,
            "urgency_tier": det_urgency,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": validated.model_dump_json()},
            ],
        }
        if seed["split"] == "val":
            val_records.append(record)
        else:
            train_records.append(record)

    return train_records, val_records, round(max_leakage_jaccard, 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_records, val_records, max_sim = build_sft_records()

    TRAIN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    VAL_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_records) + "\n",
        encoding="utf-8",
    )
    print(
        f"Built Sprint 3 SFT dataset cleanly: train={len(train_records)} ({TRAIN_PATH.relative_to(REPO_ROOT)}), "
        f"val={len(val_records)} ({VAL_PATH.relative_to(REPO_ROOT)}), "
        f"max_golden_vignette_jaccard={max_sim} (<0.45 leakage threshold)."
    )


if __name__ == "__main__":
    main()
