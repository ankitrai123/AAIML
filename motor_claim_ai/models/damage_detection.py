"""Damage localisation, category and component.

The training data only carries severity labels - there are no bounding boxes, damage
categories, components or 'no damage' photos. So:
  * damage REGION is the Grad-CAM attention region of the severity CNN (an attention
    map, NOT a trained detector - labelled as such in the UI);
  * damage CATEGORY / COMPONENT come from the claimant's report (claim form) and are
    labelled 'claimant-reported'. A segmentation model (e.g. CarDD / VehiDE) can be
    plugged in here via detect() without changing the rest of the pipeline.
"""
CATEGORIES = {"scratch": "Scratch / paint damage", "dent": "Dent", "lamp_glass": "Broken lamp / glass",
              "bumper": "Bumper damage", "panel_crush": "Crushed panel / structural"}
COMPONENTS = ["Front bumper", "Rear bumper", "Bonnet", "Boot / tailgate", "Front door", "Rear door",
              "Front fender", "Rear quarter panel", "Headlamp", "Tail lamp", "Windscreen", "Roof", "Side mirror"]

def detect(bgr, cam_box=None, reported_category=None, reported_component=None):
    return dict(
        damage_region=cam_box, region_source="Grad-CAM attention of severity CNN (not a trained detector)",
        category=reported_category, category_label=CATEGORIES.get(reported_category),
        category_source="claimant-reported" if reported_category else "not available - no labelled training data",
        component=reported_component,
        component_source="claimant-reported" if reported_component else "not available - no labelled training data",
        detector_available=False)
