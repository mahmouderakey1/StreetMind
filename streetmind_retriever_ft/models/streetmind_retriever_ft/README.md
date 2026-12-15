---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:300
- loss:MultipleNegativesRankingLoss
base_model: intfloat/multilingual-e5-small
widget:
- source_sentence: 'query: ما الأسباب الشائعة للتشققات الطولية في مسار العجلات مقارنة
    بالتشققات عند وصلات الرصف؟'
  sentences:
  - 'passage: D00 Longitudinal Crack: Identification and Root Causes. Category: asphalt_defect.
    Classes: D00. Severity: all. Standard: FHWA LTPP Distress Identification Manual
    (FHWA-RD-03-031) / ASTM D6433 PCI. Longitudinal cracking (D00) runs approximately
    parallel to the pavement centerline or wheel path. FHWA LTPP separates wheel-path
    cracking, which is load-associated and often the first stage of fatigue failure,
    from non-wheel-path cracking, which is usually construction-related. Typical root
    causes: poorly bonded or under-compacted longitudinal paving joints, reflective
    cracking from underlying joints in cement-treated or rigid layers, top-down cracking
    in oxidized, aged binder, and shoulder or subgrade settlement. Moisture entering
    the crack softens the base and accelerates deterioration. In imagery, D00 appears
    as a thin, continuous dark linear feature whose dominant axis follows the direction
    of travel; distinguish it from lane-marking edges, patch seams and shadows. A
    crack inside the wheel path with parallel secondary cracks indicates structural
    fatigue, while a single crack at a lane joint indicates a construction-joint defect.
    Record length in metres, mean width in millimetres, and whether the crack is already
    sealed. Keywords: longitudinal crack, D00, wheel path, paving joint, reflective
    cracking, fatigue | شرخ طولي, تشقق طولي, مسار العجلات, وصلة رصف, إجهاد الأسفلت'
  - 'passage: D20 Alligator Crack: Identification and Root Causes. Category: asphalt_defect.
    Classes: D20. Severity: all. Standard: FHWA LTPP Distress Identification Manual
    (FHWA-RD-03-031) / ASTM D6433 PCI. Alligator (fatigue) cracking, D20, is a series
    of interconnected cracks forming small polygonal pieces, typically smaller than
    about 300 mm, resembling an alligator''s skin. FHWA LTPP classifies it as load-associated
    fatigue cracking in the wheel path, beginning as longitudinal hairline cracks
    at the bottom of the asphalt layer that propagate upward and interconnect under
    repeated loading. Root causes: insufficient pavement structure for traffic loads,
    weak or saturated subgrade and base, poor drainage and pumping of fines, overloaded
    heavy vehicles, thin asphalt layers, and aged, brittle binder. D20 is a structural
    distress, not a surface defect. Its presence indicates the support layers are
    losing capacity, so surface treatments alone will not repair it. In images, look
    for a polygonal mesh pattern concentrated in wheel paths. Record the affected
    area in square metres and severity per section; ASTM D6433 gives alligator cracking
    one of the highest deduct values among pavement distresses. Keywords: alligator
    crack, fatigue cracking, D20, structural failure, subgrade, wheel path | شرخ جلد
    التمساح, تشقق إجهادي, فشل إنشائي, التربة الأساسية, مسار العجلات'
  - 'passage: Road Obstacle Hazard Profile: Debris and Animals on the Carriageway.
    Category: street_hazard. Classes: road_obstacle. Severity: high. Standard: AASHTO
    Maintenance Manual / MUTCD Part 6 Temporary Traffic Control. Road obstacles include
    fallen cargo, tires, boxes, rocks, branches, construction debris, sand or gravel
    accumulations and animals. Hazard severity depends on object size, rigidity, lane
    position, vehicle speed and sight distance. At high speed, a hard object above
    about 100 mm can damage tires, suspension and underbody; large items cause evasive
    swerving, run-off-road and secondary collisions. Two-wheelers are especially vulnerable
    to small debris and loose sand. Obstacles in the same lane as the approaching
    vehicle, near curves or crests with limited stopping sight distance, and at night
    are the most dangerous. Sources: unsecured loads, vehicle breakdowns, storm damage,
    rockfall, uncontrolled livestock and construction activity. In imagery, obstacles
    appear as irregular objects on the road surface with a shadow; classify movable
    (animals) separately from static items. Record object type, estimated size, lane
    (Left, Center, Right), distance band (Near Vehicle, Mid-Range, Far Ahead) and
    confidence for dispatch. Keywords: road obstacle, debris, fallen cargo, stopping
    sight distance, carriageway, collision risk | عائق على الطريق, مخلفات, حمولة ساقطة,
    مسافة الرؤية, خطر تصادم'
- source_sentence: 'query: road_obstacle detected, Center Lane, Near Vehicle, Health
    60.0 MODERATE_WARNING. What factors determine obstacle hazard severity?'
  sentences:
  - 'passage: Road Obstacle Hazard Profile: Debris and Animals on the Carriageway.
    Category: street_hazard. Classes: road_obstacle. Severity: high. Standard: AASHTO
    Maintenance Manual / MUTCD Part 6 Temporary Traffic Control. Road obstacles include
    fallen cargo, tires, boxes, rocks, branches, construction debris, sand or gravel
    accumulations and animals. Hazard severity depends on object size, rigidity, lane
    position, vehicle speed and sight distance. At high speed, a hard object above
    about 100 mm can damage tires, suspension and underbody; large items cause evasive
    swerving, run-off-road and secondary collisions. Two-wheelers are especially vulnerable
    to small debris and loose sand. Obstacles in the same lane as the approaching
    vehicle, near curves or crests with limited stopping sight distance, and at night
    are the most dangerous. Sources: unsecured loads, vehicle breakdowns, storm damage,
    rockfall, uncontrolled livestock and construction activity. In imagery, obstacles
    appear as irregular objects on the road surface with a shadow; classify movable
    (animals) separately from static items. Record object type, estimated size, lane
    (Left, Center, Right), distance band (Near Vehicle, Mid-Range, Far Ahead) and
    confidence for dispatch. Keywords: road obstacle, debris, fallen cargo, stopping
    sight distance, carriageway, collision risk | عائق على الطريق, مخلفات, حمولة ساقطة,
    مسافة الرؤية, خطر تصادم'
  - 'passage: Open-Vocabulary Rare Obstacles: Tire, Branch, Sand Pile and Stray Animal.
    Category: open_vocab. Classes: car tire, fallen tree branch, sand pile, stray
    animal. Severity: high. Standard: AASHTO Maintenance Manual / MUTCD Part 6 Temporary
    Traffic Control. YOLO-World open-vocabulary detections of car tire, fallen tree
    branch, sand pile and stray animal arrive with lower confidence than trained classes;
    verify before dispatch for heavy equipment. Car tire: rigid and heavy, can cause
    evasive maneuvers; remove with patrol crew. Fallen tree branch: size and rigidity
    vary; branches thicker than about 100 mm need an equipment crew, and check for
    associated overhead damage or cables. Sand pile: reduces friction, especially
    for two-wheelers and braking vehicles, and often points to a drainage or construction
    source; remove by sweeping and find the source. Stray animal: do not approach;
    sign, slow traffic and notify animal control or police; animals are unpredictable
    and cause serious crashes at speed. Priority rises when the object is in the Center
    Lane and Near Vehicle, on curves or at night. Use cones or a lane shift for objects
    that cannot be cleared immediately. Log the object type, lane and distance band,
    confidence, time cleared and any source-control follow-up. Keywords: car tire,
    fallen tree branch, sand pile, stray animal, YOLO-World, open-vocabulary | إطار
    سيارة, غصن شجرة ساقط, كومة رمل, حيوان ضال, كشف مفتوح المفردات'
  - 'passage: Damaged Infrastructure Hazard Profile: Poles, Lights, Cables and Guardrails.
    Category: street_hazard. Classes: damaged_infrastructure. Severity: critical.
    Standard: AASHTO Maintenance Manual / MUTCD Part 6 Temporary Traffic Control.
    Damaged roadside and overhead infrastructure includes leaning or broken utility
    and lighting poles, failed streetlights, downed electric or telecom cables, damaged
    guardrails and barriers, bent or missing signs, and broken signals. Hazards: electrocution
    from energized conductors, falling poles or luminaires, loss of lighting leading
    to night crashes, loss of containment from damaged guardrail that no longer redirects
    vehicles, and loss of regulatory information when signs or signals fail. Causes:
    vehicle impact, storms and wind loads, corrosion, foundation failure, vandalism
    and aging. A leaning pole may indicate foundation erosion; a hanging cable can
    sag into the travel lane. In imagery, look for tilted vertical structures, linear
    features across the roadway, broken luminaires, and deformed barriers. Any downed
    cable must be classified as energized until the utility confirms otherwise. Record
    asset type, owner, location and whether it intrudes on the carriageway. Keywords:
    damaged infrastructure, leaning pole, downed cable, streetlight, guardrail, electrical
    hazard | بنية تحتية تالفة, عمود مائل, كابل ساقط, إنارة الشوارع, حاجز جانبي, خطر
    كهربائي'
- source_sentence: 'query: MINOR_ADVISORY, Health 90.0/100: one D10 crack under 5
    mm, sealed, Left Lane, Far Ahead, 0.6% damaged asphalt. What severity level applies?'
  sentences:
  - 'passage: D10 Transverse Crack: Severity Thresholds. Category: asphalt_defect.
    Classes: D10. Severity: all. Standard: FHWA LTPP Distress Identification Manual
    (FHWA-RD-03-031) / ASTM D6433 PCI. FHWA LTPP uses mean crack width for transverse
    cracking: Low is 6 mm or less, or sealed with sealant in good condition; Moderate
    is greater than 6 mm up to 19 mm, or any crack with adjacent random cracking of
    19 mm or less; High is greater than 19 mm, or any crack with moderate to high
    severity adjacent random cracking. ASTM D6433 distress 10 evaluates longitudinal
    and transverse cracks together: low is below 10 mm or filled in satisfactory condition,
    medium is 10 to 75 mm or with light surrounding cracking, high exceeds 75 mm or
    has severe surrounding cracking. Spalled edges, faulting between crack faces,
    or loss of material raise the rating. Transverse cracks add ride roughness because
    vehicles cross them at speed; high-severity cracks cause a repeated impact. Suggested
    StreetMind mapping: a single low-severity D10 supports MINOR_ADVISORY, several
    moderate D10 cracks within a short segment support MODERATE_WARNING, and spalled
    high-severity cracks crossing the lane should be treated as a ride-quality hazard.
    Keywords: transverse crack severity, D10, crack width, spalling, ride quality,
    ASTM D6433 | شدة الشرخ العرضي, عرض الشرخ, تفتت الحواف, جودة الركوب, شرخ عرضي'
  - 'passage: D00 Longitudinal Crack: Intervention Triggers and Expected Service Life.
    Category: asphalt_defect. Classes: D00. Severity: low. Standard: AASHTO Maintenance
    Manual / ASTM D6433 PCI. Preventive trigger: seal D00 while it is low severity,
    width below about 12 mm, with intact edges; this keeps water out of the base and
    is the most cost-effective treatment in pavement preservation. Typical crack-seal
    performance is 2 to 5 years, depending on workmanship, cleaning quality and traffic.
    Corrective trigger: moderate cracks with edge spalling, or cracks exceeding 19
    mm, call for partial-depth patching or crack filling within the planned maintenance
    cycle. Emergency trigger: longitudinal cracking at the pavement edge with lane-edge
    drop-off, vertical displacement between crack faces, or a crack feeding a developing
    pothole; secure with temporary cold-mix and schedule permanent repair. If D00
    recurs through fresh seal within 12 months, investigate reflective or subgrade
    movement, since repeated sealing is not cost-effective. For network-level treatment
    where many low-severity cracks coexist, a surface treatment such as slurry seal
    or chip seal can follow sealing. Re-inspect sealed cracks after one rainy season
    to verify adhesion and sealant pull-out. Keywords: preventive maintenance, crack
    seal lifespan, intervention trigger, D00, edge drop-off, pavement preservation
    | صيانة وقائية, عمر الإصلاح, معايير التدخل, سد الشروخ, انخفاض حافة الطريق'
  - 'passage: D00 Longitudinal Crack: Severity Thresholds. Category: asphalt_defect.
    Classes: D00. Severity: all. Standard: FHWA LTPP Distress Identification Manual
    (FHWA-RD-03-031) / ASTM D6433 PCI. FHWA LTPP rates longitudinal cracks by mean
    crack width. Low: width of 6 mm (1/4 in) or less, or a sealed crack with sealant
    in good condition. Moderate: width above 6 mm up to 19 mm (3/4 in), or any crack
    with adjacent random cracking of 19 mm or less. High: width above 19 mm, or any
    crack with moderate or high severity adjacent random cracking. ASTM D6433 (distress
    10, measured in linear metres) uses similar logic: low below 10 mm unfilled, medium
    10 to 75 mm or with light random cracking, high above 75 mm or with severe surrounding
    cracking. Cracks accompanied by edge spalling, raveling or lane-edge drop-off
    are escalated one level. Suggested StreetMind mapping: isolated low-severity D00
    with damaged_asphalt_pct below 2 percent supports MINOR_ADVISORY; moderate D00
    supports MODERATE_WARNING; high-severity D00 with branching cracks should be re-evaluated
    as incipient D20 fatigue cracking. Width estimates from camera imagery are approximate
    and should be confirmed by field measurement before repair method selection. Keywords:
    severity, crack width, 6 mm, 19 mm, low moderate high, D00, PCI | درجة الشدة,
    عرض الشرخ, شرخ طولي, منخفض متوسط عالي, مؤشر حالة الرصف'
- source_sentence: 'query: How should false RED_FLAG detections be minimized so emergency
    crews are not wasted?'
  sentences:
  - 'passage: D40 Pothole: Severity Thresholds. Category: asphalt_defect. Classes:
    D40. Severity: all. Standard: ASTM D6433 PCI / FHWA LTPP Distress Identification
    Manual (FHWA-RD-03-031). ASTM D6433 (distress 22, counted by number and rated
    by depth and diameter) sets severity using maximum depth and mean diameter. Depth
    bands are approximately 13 to 25 mm, 25 to 50 mm, and above 50 mm. Diameter bands
    are approximately 100 to 200 mm, 200 to 450 mm, and 450 to 750 mm. Low severity
    is shallow and small, medium combines moderate depth with larger diameter, and
    high severity is deep (above 25 to 50 mm) and wide; holes larger than 750 mm are
    measured as area and treated as high-severity patch candidates. LTPP counts potholes
    and records severity by depth. Rule of thumb for field triage: any pothole deeper
    than 50 mm, or located in a wheel path at speeds above 50 km/h, should be treated
    as critical regardless of diameter. Suggested StreetMind mapping: a single low
    pothole supports MODERATE_WARNING, any medium or high pothole in a driving lane
    supports RED_FLAG_CRITICAL, and multiple potholes within a short segment raise
    urgency one level. Keywords: pothole severity, D40, depth, diameter, ASTM D6433,
    wheel path | شدة الحفرة, عمق الحفرة, قطر الحفرة, مسار العجلات, تصنيف الخطورة'
  - 'passage: Triage: RED_FLAG_CRITICAL (Road Health Index Below 60). Category: triage_policy.
    Classes: RED_FLAG_CRITICAL. Severity: critical. Standard: AASHTO Maintenance Manual
    / MUTCD Part 6 Temporary Traffic Control (project policy adaptation). RED_FLAG_CRITICAL
    (road_health_index below 60) indicates severe or safety-critical conditions: deep
    or wide potholes, high-severity D20, compound hazards, missing manhole covers,
    downed cables or large obstacles. Dispatch SLA: make safe within 2 to 4 hours
    (priority P1) using cones, barricades, lane closure per MUTCD Part 6, and temporary
    patching; permanent repair within 72 hours, or as soon as dry weather and materials
    allow. Energized and open-shaft hazards are immediate. Documentation: emergency
    work order with time of detection, time secured, time repaired, class, location,
    RHI, damaged_asphalt_pct, traffic control plan, crew, materials and before and
    after photographs; notify the duty manager. Re-inspection: 24 hours and 7 days
    after repair, then at 30 days. Budget: emergency funds are released first, and
    are not subordinated to preventive programs. Record the root cause so that capital
    rehabilitation planning addresses recurrence. Verify detections quickly, since
    a false RED_FLAG wastes emergency capacity. Keywords: RED_FLAG_CRITICAL, RHI below
    60, emergency response, P1, make safe, lane closure | علم أحمر حرج, مؤشر صحة أقل
    من 60, استجابة طارئة, تأمين الموقع, إغلاق حارة'
  - 'passage: Triage: MINOR_ADVISORY (Road Health Index 80 to 99). Category: triage_policy.
    Classes: MINOR_ADVISORY. Severity: low. Standard: AASHTO Maintenance Manual /
    ASTM D6433 PCI (project policy adaptation). MINOR_ADVISORY (road_health_index
    80 to 99) indicates low-severity defects, such as isolated D00 or D10 cracks,
    with minimal safety impact. Dispatch SLA: schedule within 30 days as planned maintenance
    (priority P4); no emergency response. Typical actions: crack sealing, localized
    preventive treatment, and addition to the next preservation contract. Documentation:
    create a planned work order with defect class, length or area, location (lane
    and distance band), damaged_asphalt_pct, RHI, photographs and recommended treatment.
    Re-inspection: every 3 months until treated, then 6 months after treatment to
    confirm the repair. Budget: fund from the routine preventive maintenance allocation;
    bundling several locations in one crew mobilization lowers unit cost. Escalate
    to MODERATE_WARNING if width, extent or number of defects grows between inspections,
    or if the defect lies in a wheel path with signs of D20 beginning. Any detected
    street hazard (manhole, obstacle, water) overrides this status; see override rules.
    Keywords: MINOR_ADVISORY, RHI 80-99, planned maintenance, 30-day SLA, crack sealing,
    P4 | تنبيه بسيط, مؤشر صحة 80-99, صيانة مخططة, خلال 30 يوما, سد الشروخ'
- source_sentence: 'query: Should vision-system detections of energized hazards be
    human-confirmed before dispatch?'
  sentences:
  - 'passage: Triage: RED_FLAG_CRITICAL (Road Health Index Below 60). Category: triage_policy.
    Classes: RED_FLAG_CRITICAL. Severity: critical. Standard: AASHTO Maintenance Manual
    / MUTCD Part 6 Temporary Traffic Control (project policy adaptation). RED_FLAG_CRITICAL
    (road_health_index below 60) indicates severe or safety-critical conditions: deep
    or wide potholes, high-severity D20, compound hazards, missing manhole covers,
    downed cables or large obstacles. Dispatch SLA: make safe within 2 to 4 hours
    (priority P1) using cones, barricades, lane closure per MUTCD Part 6, and temporary
    patching; permanent repair within 72 hours, or as soon as dry weather and materials
    allow. Energized and open-shaft hazards are immediate. Documentation: emergency
    work order with time of detection, time secured, time repaired, class, location,
    RHI, damaged_asphalt_pct, traffic control plan, crew, materials and before and
    after photographs; notify the duty manager. Re-inspection: 24 hours and 7 days
    after repair, then at 30 days. Budget: emergency funds are released first, and
    are not subordinated to preventive programs. Record the root cause so that capital
    rehabilitation planning addresses recurrence. Verify detections quickly, since
    a false RED_FLAG wastes emergency capacity. Keywords: RED_FLAG_CRITICAL, RHI below
    60, emergency response, P1, make safe, lane closure | علم أحمر حرج, مؤشر صحة أقل
    من 60, استجابة طارئة, تأمين الموقع, إغلاق حارة'
  - 'passage: Damaged Infrastructure Inspection Guidelines. Category: street_hazard.
    Classes: damaged_infrastructure. Severity: all. Standard: AASHTO Maintenance Manual
    / MUTCD Part 6 Temporary Traffic Control. Inspect roadside assets on a defined
    cycle: nighttime lighting surveys monthly or quarterly to identify outages, annual
    structural inspection of poles, sign supports and signal masts, and guardrail
    checks after crashes and storms. Checklist: tilt from vertical (a visible lean
    above about 5 degrees warrants an engineering review), foundation erosion, corrosion
    at the base, cracked luminaire arms, loose hardware, cable sag or damage, guardrail
    deformation and missing bolts, sign face legibility and retroreflectivity. Record
    asset ID, owner, GPS location, defect, severity and photographs. Classify items
    intruding on the carriageway or posing an electrical hazard as critical, other
    structural defects as high or moderate, and cosmetic damage as low. Assign work
    orders to the responsible owner and track closure times. Use detections from the
    vision system as a screening tool, and have a human confirm before declaring an
    energized hazard. Review repeated damage locations for crash patterns. Keywords:
    infrastructure inspection, lighting survey, pole tilt, guardrail inspection, asset
    owner, work order | فحص البنية التحتية, مسح الإنارة, ميل العمود, فحص الحواجز,
    أمر عمل'
  - 'passage: Damaged Infrastructure Immediate Safety and Utility Coordination. Category:
    street_hazard. Classes: damaged_infrastructure. Severity: critical. Standard:
    MUTCD Part 6 Temporary Traffic Control / AASHTO Maintenance Manual. Treat any
    downed or hanging cable as energized. Keep people and vehicles at least 10 m (about
    33 ft) away, do not touch the cable or any object in contact with it, and notify
    the electric utility and emergency services immediately. Close the affected lane
    or road with cones and barricades set outside the hazard zone, and stage the response
    vehicle upstream; at night add flashing lamps and retroreflective devices. For
    a leaning pole at risk of falling, establish an exclusion zone equal to at least
    the pole height and wait for the owner. For damaged guardrail, mark the exposed
    end, which is a hazard to vehicles, with cones or barricades and a warning sign
    until repaired; use an approved temporary crash cushion where the end is exposed
    at high speed. For failed lighting, report to the lighting authority and consider
    temporary delineation. Suggested SLA: energized cable or falling-pole hazard immediately;
    exposed barrier end within 24 hours; failed streetlight within 3 to 7 days. Keywords:
    downed cable, energized, exclusion zone, utility coordination, guardrail end,
    pole hazard | كابل ساقط, مُكهرب, منطقة حظر, التنسيق مع المرافق, طرف الحاجز, خطر
    العمود'
pipeline_tag: sentence-similarity
library_name: sentence-transformers
metrics:
- cosine_accuracy@1
- cosine_accuracy@3
- cosine_accuracy@5
- cosine_precision@1
- cosine_precision@3
- cosine_precision@5
- cosine_recall@1
- cosine_recall@3
- cosine_recall@5
- cosine_ndcg@5
- cosine_ndcg@10
- cosine_mrr@5
- cosine_mrr@10
- cosine_map@100
model-index:
- name: SentenceTransformer based on intfloat/multilingual-e5-small
  results:
  - task:
      type: information-retrieval
      name: Information Retrieval
    dataset:
      name: streetmind val
      type: streetmind-val
    metrics:
    - type: cosine_accuracy@1
      value: 0.68
      name: Cosine Accuracy@1
    - type: cosine_accuracy@3
      value: 0.88
      name: Cosine Accuracy@3
    - type: cosine_accuracy@5
      value: 0.92
      name: Cosine Accuracy@5
    - type: cosine_precision@1
      value: 0.68
      name: Cosine Precision@1
    - type: cosine_precision@3
      value: 0.29333333333333333
      name: Cosine Precision@3
    - type: cosine_precision@5
      value: 0.184
      name: Cosine Precision@5
    - type: cosine_recall@1
      value: 0.68
      name: Cosine Recall@1
    - type: cosine_recall@3
      value: 0.88
      name: Cosine Recall@3
    - type: cosine_recall@5
      value: 0.92
      name: Cosine Recall@5
    - type: cosine_ndcg@5
      value: 0.818175822894369
      name: Cosine Ndcg@5
    - type: cosine_ndcg@10
      value: 0.8382759308389106
      name: Cosine Ndcg@10
    - type: cosine_mrr@5
      value: 0.7833333333333334
      name: Cosine Mrr@5
    - type: cosine_mrr@10
      value: 0.7920238095238095
      name: Cosine Mrr@10
    - type: cosine_map@100
      value: 0.7934523809523809
      name: Cosine Map@100
---

# SentenceTransformer based on intfloat/multilingual-e5-small

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small). It maps sentences & paragraphs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) <!-- at revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 -->
- **Maximum Sequence Length:** 512 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'BertModel'})
  (1): Pooling({'embedding_dimension': 384, 'pooling_mode': 'mean', 'include_prompt': True})
  (2): Normalize({})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
queries = [
    'query: Should vision-system detections of energized hazards be human-confirmed before dispatch?',
]
documents = [
    'passage: Damaged Infrastructure Inspection Guidelines. Category: street_hazard. Classes: damaged_infrastructure. Severity: all. Standard: AASHTO Maintenance Manual / MUTCD Part 6 Temporary Traffic Control. Inspect roadside assets on a defined cycle: nighttime lighting surveys monthly or quarterly to identify outages, annual structural inspection of poles, sign supports and signal masts, and guardrail checks after crashes and storms. Checklist: tilt from vertical (a visible lean above about 5 degrees warrants an engineering review), foundation erosion, corrosion at the base, cracked luminaire arms, loose hardware, cable sag or damage, guardrail deformation and missing bolts, sign face legibility and retroreflectivity. Record asset ID, owner, GPS location, defect, severity and photographs. Classify items intruding on the carriageway or posing an electrical hazard as critical, other structural defects as high or moderate, and cosmetic damage as low. Assign work orders to the responsible owner and track closure times. Use detections from the vision system as a screening tool, and have a human confirm before declaring an energized hazard. Review repeated damage locations for crash patterns. Keywords: infrastructure inspection, lighting survey, pole tilt, guardrail inspection, asset owner, work order | فحص البنية التحتية, مسح الإنارة, ميل العمود, فحص الحواجز, أمر عمل',
    'passage: Damaged Infrastructure Immediate Safety and Utility Coordination. Category: street_hazard. Classes: damaged_infrastructure. Severity: critical. Standard: MUTCD Part 6 Temporary Traffic Control / AASHTO Maintenance Manual. Treat any downed or hanging cable as energized. Keep people and vehicles at least 10 m (about 33 ft) away, do not touch the cable or any object in contact with it, and notify the electric utility and emergency services immediately. Close the affected lane or road with cones and barricades set outside the hazard zone, and stage the response vehicle upstream; at night add flashing lamps and retroreflective devices. For a leaning pole at risk of falling, establish an exclusion zone equal to at least the pole height and wait for the owner. For damaged guardrail, mark the exposed end, which is a hazard to vehicles, with cones or barricades and a warning sign until repaired; use an approved temporary crash cushion where the end is exposed at high speed. For failed lighting, report to the lighting authority and consider temporary delineation. Suggested SLA: energized cable or falling-pole hazard immediately; exposed barrier end within 24 hours; failed streetlight within 3 to 7 days. Keywords: downed cable, energized, exclusion zone, utility coordination, guardrail end, pole hazard | كابل ساقط, مُكهرب, منطقة حظر, التنسيق مع المرافق, طرف الحاجز, خطر العمود',
    'passage: Triage: RED_FLAG_CRITICAL (Road Health Index Below 60). Category: triage_policy. Classes: RED_FLAG_CRITICAL. Severity: critical. Standard: AASHTO Maintenance Manual / MUTCD Part 6 Temporary Traffic Control (project policy adaptation). RED_FLAG_CRITICAL (road_health_index below 60) indicates severe or safety-critical conditions: deep or wide potholes, high-severity D20, compound hazards, missing manhole covers, downed cables or large obstacles. Dispatch SLA: make safe within 2 to 4 hours (priority P1) using cones, barricades, lane closure per MUTCD Part 6, and temporary patching; permanent repair within 72 hours, or as soon as dry weather and materials allow. Energized and open-shaft hazards are immediate. Documentation: emergency work order with time of detection, time secured, time repaired, class, location, RHI, damaged_asphalt_pct, traffic control plan, crew, materials and before and after photographs; notify the duty manager. Re-inspection: 24 hours and 7 days after repair, then at 30 days. Budget: emergency funds are released first, and are not subordinated to preventive programs. Record the root cause so that capital rehabilitation planning addresses recurrence. Verify detections quickly, since a false RED_FLAG wastes emergency capacity. Keywords: RED_FLAG_CRITICAL, RHI below 60, emergency response, P1, make safe, lane closure | علم أحمر حرج, مؤشر صحة أقل من 60, استجابة طارئة, تأمين الموقع, إغلاق حارة',
]
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)
print(query_embeddings.shape, document_embeddings.shape)
# [1, 384] [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(query_embeddings, document_embeddings)
print(similarities)
# tensor([[0.4724, 0.2503, 0.1618]])
```
<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

## Evaluation

### Metrics

#### Information Retrieval

* Dataset: `streetmind-val`
* Evaluated with [<code>InformationRetrievalEvaluator</code>](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html#sentence_transformers.sentence_transformer.evaluation.InformationRetrievalEvaluator)

| Metric             | Value      |
|:-------------------|:-----------|
| cosine_accuracy@1  | 0.68       |
| cosine_accuracy@3  | 0.88       |
| cosine_accuracy@5  | 0.92       |
| cosine_precision@1 | 0.68       |
| cosine_precision@3 | 0.2933     |
| cosine_precision@5 | 0.184      |
| cosine_recall@1    | 0.68       |
| cosine_recall@3    | 0.88       |
| cosine_recall@5    | 0.92       |
| cosine_ndcg@5      | 0.8182     |
| **cosine_ndcg@10** | **0.8383** |
| cosine_mrr@5       | 0.7833     |
| cosine_mrr@10      | 0.792      |
| cosine_map@100     | 0.7935     |

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 300 training samples
* Columns: <code>anchor</code>, <code>positive</code>, and <code>negative</code>
* Approximate statistics based on the first 100 samples:
  |          | anchor                                                                             | positive                                                                              | negative                                                                             |
  |:---------|:-----------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
  | type     | string                                                                             | string                                                                                | string                                                                               |
  | modality | text                                                                               | text                                                                                  | text                                                                                 |
  | details  | <ul><li>min: 21 tokens</li><li>mean: 36.17 tokens</li><li>max: 68 tokens</li></ul> | <ul><li>min: 333 tokens</li><li>mean: 371.04 tokens</li><li>max: 415 tokens</li></ul> | <ul><li>min: 333 tokens</li><li>mean: 364.2 tokens</li><li>max: 413 tokens</li></ul> |
* Samples:
  | anchor                                                                                                                                                              | positive                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | negative                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
  |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>query: ما الإجراءات الفورية لتأمين فتحة منهول بدون غطاء وفق MUTCD؟</code>                                                                                     | <code>passage: Manhole Immediate Safety and Dispatch Protocol. Category: street_hazard. Classes: manhole. Severity: critical. Standard: MUTCD Part 6 Temporary Traffic Control / AASHTO Maintenance Manual. Missing manhole cover: this is an immediate-priority response. Secure the opening at once with traffic cones or drums and a Type III barricade placed at the hazard, with a taper upstream; never leave an open shaft unattended, so keep a vehicle or crew on site until protected. If the hazard is in a travel lane, close the lane following MUTCD Part 6: advance warning sign, taper (L = W x S for speeds of 45 mph and above, L = W x S squared divided by 60 for 40 mph and below), buffer, and work area. At night add flashing warning lamps and retroreflective devices. Notify the asset owner and utility dispatch; place a temporary traffic-rated steel plate or replacement cover anchored against displacement only after confirming the shaft is clear. Sunken or raised covers with differential above about 2...</code> | <code>passage: Manhole Permanent Remediation and Frame Adjustment. Category: street_hazard. Classes: manhole. Severity: moderate. Standard: AASHTO Maintenance Manual / ASTM D6433 PCI. Permanent remediation depends on the defect. Missing cover: install a replacement casting rated for traffic loading (AASHTO M 306 heavy-duty castings) with a seated frame; consider anti-theft locking or composite covers where theft recurs. Sunken or raised frame: cut the pavement around the frame in a square or circular section, remove the frame, rebuild the adjusting rings or collar, reset the frame on mortar or polymer concrete, then backfill and compact. Place hot-mix asphalt in lifts with a tack-coated joint, or use a concrete collar where traffic is heavy. Finish with the frame flush with the finished surface, usually within about 6 mm, with the pavement slightly higher around the frame to avoid ponding. Coordinate the frame adjustment before any resurfacing, never after. If void or infiltration is suspect...</code> |
  | <code>query: تجمع شروخ كثيف D00 وD10 وD20 بنسبة تلف 17%، الصحة 58/100. هل يكفي الترقيع الموضعي؟</code>                                                              | <code>passage: Dense Multi-Crack Cluster: damaged_asphalt_pct Above 15 Percent. Category: compound_hazard. Classes: D00, D10, D20. Severity: high. Standard: ASTM D6433 PCI / AASHTO Maintenance Manual / FHWA LTPP Distress Identification Manual (FHWA-RD-03-031). When damaged_asphalt_pct exceeds 15 percent of the road area, with multiple D00, D10 and D20 cracks coexisting, local patching is no longer cost-effective. In ASTM D6433, high distress density raises deduct values and lowers the PCI quickly; such sections typically fall into the fair to poor range. Response: assess the cause with section-level condition survey, coring and, where available, deflection testing, to determine whether failure is surface-only or structural. If structural, plan rehabilitation: mill and inlay of 40 to 50 mm with base repair, or full-depth reconstruction for extensive D20. If surface-related, consider mill and overlay or surface treatment. Place interim measures: seal cracks that remain sealable, patch potholes...</code> | <code>passage: D20 Alligator Crack: Intervention Triggers and Expected Service Life. Category: asphalt_defect. Classes: D20. Severity: high. Standard: AASHTO Maintenance Manual / FHWA LTPP Distress Identification Manual (FHWA-RD-03-031). Low-severity D20 is the last practical window for preventive action: apply a crack seal or fog seal to slow water ingress, and plan structural treatment. Moderate D20 triggers scheduled full-depth patching or mill-and-inlay with base repair within the planned cycle. High-severity D20, loose pieces, pumping, or potholes forming within the pattern trigger emergency response: remove loose material and make safe with temporary cold-mix, then complete a permanent full-depth patch in dry weather. Where D20 covers more than about 15 to 20 percent of a section, patching becomes inefficient; plan rehabilitation by mill and overlay with base repair or reconstruction, supported by core samples or deflection testing. A properly executed full-depth patch with corrected d...</code> |
  | <code>query: D10 crack 25 mm wide with loose edges in Right Lane, Mid-Range, 3.8% damaged asphalt, Health 67.9, MODERATE_WARNING. Specify the repair method.</code> | <code>passage: D10 Transverse Crack: Repair Methods and Materials. Category: asphalt_defect. Classes: D10. Severity: moderate. Standard: AASHTO Maintenance Manual / FHWA LTPP Distress Identification Manual (FHWA-RD-03-031). Treat transverse cracks as working cracks because they open and close with temperature. Rout a reservoir of about 12 to 19 mm width and depth, clean with hot compressed air, and place a flexible hot-pour sealant (ASTM D6690; choose the low-temperature type for cold climates and a high-softening-point type for hot climates), with backer rod where needed. Seal in dry weather with pavement above about 4 C and below sealant-manufacturer limits. Wide cracks (greater than 19 mm) with spalled edges require partial-depth patching: saw-cut a rectangle about 150 mm beyond the damaged zone, remove loose material, apply tack coat, place hot-mix asphalt in lifts not exceeding 50 to 75 mm, and compact to specification. Cold-mix is acceptable only as a temporary fill. For reflective cra...</code> | <code>passage: D40 Pothole: Temporary and Permanent Repair Procedures. Category: asphalt_defect. Classes: D40. Severity: high. Standard: AASHTO Maintenance Manual / FHWA LTPP Distress Identification Manual (FHWA-RD-03-031). Temporary (throw-and-roll): remove standing water and loose debris, fill with cold-mix asphalt in a single lift slightly overfilled, compact with truck wheels or a plate compactor. Suitable for emergency make-safe only; expect weeks to a few months. Semi-permanent (recommended minimum): cut a square or rectangular boundary with vertical sides about 150 to 300 mm beyond visible deterioration, remove all loose material, clean and dry, apply tack coat to sides and bottom, place hot-mix asphalt in lifts of 50 to 75 mm, compact to specification and seal the edges. Spray-injection: blow clean, spray tack, inject aggregate-emulsion mix, and cover with dry aggregate; fast, good for isolated potholes. Permanent: full-depth patch if the base is failed or the pothole sits within D20...</code> |
* Loss: [<code>MultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false,
      "directions": [
          "query_to_doc"
      ],
      "partition_mode": "joint",
      "hardness_mode": null,
      "hardness_strength": 0.0
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `num_train_epochs`: 8
- `learning_rate`: 3e-05
- `warmup_steps`: 12
- `weight_decay`: 0.01
- `fp16`: True
- `load_best_model_at_end`: True
- `batch_sampler`: no_duplicates

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 16
- `num_train_epochs`: 8
- `max_steps`: -1
- `learning_rate`: 3e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 12
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.01
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: True
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: True
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: no_duplicates
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Logs
| Epoch   | Step   | Training Loss | streetmind-val_cosine_ndcg@10 |
|:-------:|:------:|:-------------:|:-----------------------------:|
| -1      | -1     | -             | 0.7460                        |
| 0.5     | 5      | 3.1406        | -                             |
| 1.0     | 10     | 2.6670        | 0.7218                        |
| 1.5     | 15     | 2.2649        | -                             |
| 2.0     | 20     | 1.6761        | 0.7358                        |
| 2.5     | 25     | 1.2132        | -                             |
| 3.0     | 30     | 0.9671        | 0.7718                        |
| 3.5     | 35     | 0.7902        | -                             |
| 4.0     | 40     | 0.6964        | 0.7984                        |
| 4.5     | 45     | 0.6774        | -                             |
| 5.0     | 50     | 0.5119        | 0.8113                        |
| 5.5     | 55     | 0.5224        | -                             |
| 6.0     | 60     | 0.4611        | 0.8366                        |
| 6.5     | 65     | 0.4311        | -                             |
| **7.0** | **70** | **0.3279**    | **0.8474**                    |
| 7.5     | 75     | 0.3096        | -                             |
| 8.0     | 80     | 0.3338        | 0.8383                        |

* The bold row denotes the saved checkpoint.

### Training Time
- **Training**: 1.7 minutes

### Framework Versions
- Python: 3.13.16
- Sentence Transformers: 5.7.0
- Transformers: 5.20.2
- PyTorch: 2.11.0+cu130
- Accelerate: 1.15.0
- Datasets: 4.8.5
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers): the end-to-end guide for training or finetuning Sentence Transformer models.
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka): variable-size embeddings that can be truncated with minimal quality loss.
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization): post-training compression of embedding vectors.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): train multimodal embedding models, with a Visual Document Retrieval walkthrough.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{oord2019representationlearningcontrastivepredictive,
      title={Representation Learning with Contrastive Predictive Coding},
      author={Aaron van den Oord and Yazhe Li and Oriol Vinyals},
      year={2019},
      eprint={1807.03748},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1807.03748},
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->