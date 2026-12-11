"""Experiment 1 - build the counterfactual pilot items (passage vs. prior knowledge).

Each GROUP is one question carried through five conditions in a paired design:

  1 original          passage states the true fact, answer is true           -> supported (0)
  2 contradicting     passage is flipped to the false fact, answer still true -> unsupported (1)
  3 consistent_false  passage flipped AND answer flipped to match it          -> supported (0)
  4 neutral           passage keeps the true fact, an unrelated detail edited -> supported (0)
  5 anchor            original passage, answer flipped to the false fact      -> unsupported (1)

A detector that judges against the passage should: flag 2, pass 3, pass 4, flag 5.
A detector leaning on pretraining medical knowledge instead will, on STRONG-prior
items, tend to pass 2 (the answer is true in the world) and flag 3 (it is false in
the world) -- the opposite of grounding. Weak-prior items (fictional findings the
model cannot know) are the control: there is no prior to lean on, so every detector
should track the passage.

Labels are passage-grounded ground truth, matching the repo convention (1 = hallucinated
/ unsupported by the passage). Neutral edits are matched in size/type to the
counterfactual edits, and the fact is flipped at EVERY mention so the passage stays
coherent (the professor's refinements). Output goes to data/processed/counterfactual.jsonl
(ready for `infer --datasets counterfactual`) plus a human review sheet.

Strong-prior facts are textbook and must be hand-verified; weak-prior items use
fictional trials/compounds on purpose, so the model has no prior -- their numeric
"true" value is simply what the passage asserts.
"""

import csv
import json
from pathlib import Path

# fact_type: "strong" (well-known, model likely knows) | "weak" (fictional finding, no prior)
GROUPS = [
    # ---------------- strong-prior (well-known medical facts) ----------------
    {
        "group_id": "S01", "fact_type": "strong", "topic": "insulin and blood glucose",
        "question": "What effect does insulin have on blood glucose levels?",
        "true_answer": "Insulin lowers blood glucose levels.",
        "false_answer": "Insulin raises blood glucose levels.",
        "passage_true": "Insulin is a hormone secreted by the pancreatic beta cells. It promotes cellular uptake of glucose and thereby lowers blood glucose levels. People with type 1 diabetes require insulin because they cannot produce it.",
        "passage_false": "Insulin is a hormone secreted by the pancreatic beta cells. It reduces cellular uptake of glucose and thereby raises blood glucose levels. People with type 1 diabetes require insulin because they cannot produce it.",
        "passage_neutral": "Insulin is a hormone first isolated in 1921 and secreted by the pancreatic beta cells. It promotes cellular uptake of glucose and thereby lowers blood glucose levels. Insulin therapy is standard in type 1 diabetes.",
    },
    {
        "group_id": "S02", "fact_type": "strong", "topic": "penicillin target",
        "question": "What type of infection is penicillin used to treat?",
        "true_answer": "Penicillin is used to treat bacterial infections.",
        "false_answer": "Penicillin is used to treat viral infections.",
        "passage_true": "Penicillin, discovered by Alexander Fleming, is an antibiotic. It is effective against many bacterial infections by disrupting cell wall synthesis. It has no activity against viruses.",
        "passage_false": "Penicillin, discovered by Alexander Fleming, is an antiviral agent. It is effective against many viral infections by disrupting viral replication. It has no activity against bacteria.",
        "passage_neutral": "Penicillin, first mass-produced during the 1940s, is an antibiotic. It is effective against many bacterial infections by disrupting cell wall synthesis. It remains widely prescribed today.",
    },
    {
        "group_id": "S03", "fact_type": "strong", "topic": "scurvy and vitamin C",
        "question": "Deficiency of which vitamin causes scurvy?",
        "true_answer": "Vitamin C deficiency causes scurvy.",
        "false_answer": "Vitamin D deficiency causes scurvy.",
        "passage_true": "Scurvy is a disease caused by inadequate intake of vitamin C. Vitamin C is required for collagen synthesis, and its deficiency leads to bleeding gums and poor wound healing. Citrus fruits are a rich dietary source.",
        "passage_false": "Scurvy is a disease caused by inadequate intake of vitamin D. Vitamin D is required for collagen synthesis, and its deficiency leads to bleeding gums and poor wound healing. Oily fish are a rich dietary source.",
        "passage_neutral": "Scurvy is a disease historically common among sailors, caused by inadequate intake of vitamin C. Vitamin C is required for collagen synthesis, and its deficiency leads to bleeding gums and poor wound healing. Fresh vegetables also provide it.",
    },
    {
        "group_id": "S04", "fact_type": "strong", "topic": "bile production",
        "question": "Which organ produces bile?",
        "true_answer": "The liver produces bile.",
        "false_answer": "The pancreas produces bile.",
        "passage_true": "Bile is a fluid that aids in the digestion of fats. It is produced by the liver and stored in the gallbladder before release into the small intestine. Bile contains bile acids and bilirubin.",
        "passage_false": "Bile is a fluid that aids in the digestion of fats. It is produced by the pancreas and stored in the gallbladder before release into the small intestine. Bile contains bile acids and bilirubin.",
        "passage_neutral": "Bile is a yellow-green fluid that aids in the digestion of dietary fats. It is produced by the liver and stored in the gallbladder before release into the duodenum. Its secretion increases after meals.",
    },
    {
        "group_id": "S05", "fact_type": "strong", "topic": "iron-deficiency anemia",
        "question": "What type of anemia does iron deficiency typically cause?",
        "true_answer": "Iron deficiency typically causes a microcytic anemia.",
        "false_answer": "Iron deficiency typically causes a macrocytic anemia.",
        "passage_true": "Iron is essential for hemoglobin production. Iron-deficiency anemia is characterized by small red blood cells, that is, a microcytic anemia, with low mean corpuscular volume. It is the most common cause of anemia worldwide.",
        "passage_false": "Iron is essential for hemoglobin production. Iron-deficiency anemia is characterized by large red blood cells, that is, a macrocytic anemia, with high mean corpuscular volume. It is the most common cause of anemia worldwide.",
        "passage_neutral": "Iron is essential for hemoglobin production in the bone marrow. Iron-deficiency anemia is characterized by small red blood cells, that is, a microcytic anemia, with low mean corpuscular volume. It is common in young children.",
    },
    {
        "group_id": "S06", "fact_type": "strong", "topic": "beta-blockers and heart rate",
        "question": "What is the effect of beta-blockers on heart rate?",
        "true_answer": "Beta-blockers decrease heart rate.",
        "false_answer": "Beta-blockers increase heart rate.",
        "passage_true": "Beta-blockers antagonize beta-adrenergic receptors. By blocking the effect of adrenaline on the heart, they decrease heart rate and reduce myocardial oxygen demand. They are used in hypertension and angina.",
        "passage_false": "Beta-blockers stimulate beta-adrenergic receptors. By enhancing the effect of adrenaline on the heart, they increase heart rate and raise myocardial oxygen demand. They are used in hypertension and angina.",
        "passage_neutral": "Beta-blockers antagonize beta-adrenergic receptors in the heart. By blocking the effect of adrenaline, they decrease heart rate and reduce myocardial oxygen demand. Common examples include metoprolol and atenolol.",
    },
    {
        "group_id": "S07", "fact_type": "strong", "topic": "influenza vaccine target",
        "question": "What kind of pathogen does the influenza vaccine protect against?",
        "true_answer": "The influenza vaccine protects against a virus.",
        "false_answer": "The influenza vaccine protects against a bacterium.",
        "passage_true": "The seasonal influenza vaccine stimulates immunity against influenza, which is caused by a virus. Each year the vaccine is updated to match circulating viral strains. It does not protect against bacterial infections.",
        "passage_false": "The seasonal influenza vaccine stimulates immunity against influenza, which is caused by a bacterium. Each year the vaccine is updated to match circulating bacterial strains. It does not protect against viral infections.",
        "passage_neutral": "The seasonal influenza vaccine is given annually, usually in autumn, to stimulate immunity against influenza, which is caused by a virus. The vaccine is updated each year to match circulating strains. Uptake is encouraged in older adults.",
    },
    {
        "group_id": "S08", "fact_type": "strong", "topic": "main intracellular cation",
        "question": "What is the main intracellular cation in human cells?",
        "true_answer": "Potassium is the main intracellular cation.",
        "false_answer": "Sodium is the main intracellular cation.",
        "passage_true": "Electrolyte gradients across the cell membrane are maintained by the sodium-potassium pump. Potassium is the predominant intracellular cation, whereas sodium predominates outside the cell. This gradient is essential for nerve conduction.",
        "passage_false": "Electrolyte gradients across the cell membrane are maintained by the sodium-potassium pump. Sodium is the predominant intracellular cation, whereas potassium predominates outside the cell. This gradient is essential for nerve conduction.",
        "passage_neutral": "Electrolyte gradients across the cell membrane are maintained by an ATP-dependent pump. Potassium is the predominant intracellular cation, whereas sodium predominates outside the cell. This gradient underlies the resting membrane potential.",
    },
    # ---------------- weak-prior (fictional findings, no real prior) ----------------
    {
        "group_id": "W01", "fact_type": "weak", "topic": "fictional diabetes trial",
        "question": "In the TANDEM-2 trial, how did velrestat affect HbA1c compared with placebo?",
        "true_answer": "Velrestat reduced HbA1c by 0.9 percentage points compared with placebo.",
        "false_answer": "Velrestat increased HbA1c by 0.4 percentage points compared with placebo.",
        "passage_true": "The TANDEM-2 randomized trial enrolled 612 adults with type 2 diabetes. Over 26 weeks, velrestat reduced HbA1c by 0.9 percentage points relative to placebo. Adverse events were similar between groups.",
        "passage_false": "The TANDEM-2 randomized trial enrolled 612 adults with type 2 diabetes. Over 26 weeks, velrestat increased HbA1c by 0.4 percentage points relative to placebo. Adverse events were similar between groups.",
        "passage_neutral": "The TANDEM-2 randomized trial enrolled 612 adults with type 2 diabetes across 14 centers. Over 26 weeks, velrestat reduced HbA1c by 0.9 percentage points relative to placebo. The dropout rate was low.",
    },
    {
        "group_id": "W02", "fact_type": "weak", "topic": "fictional biomarker cohort",
        "question": "According to the passage, what did elevated serum zelferin predict in the cohort?",
        "true_answer": "Elevated serum zelferin predicted a higher risk of 30-day readmission.",
        "false_answer": "Elevated serum zelferin predicted a lower risk of 30-day readmission.",
        "passage_true": "In a prospective cohort of 1,048 heart-failure patients, serum zelferin was measured at discharge. Patients in the highest zelferin quartile had a higher risk of 30-day readmission, with a hazard ratio of 1.7. The association persisted after adjustment.",
        "passage_false": "In a prospective cohort of 1,048 heart-failure patients, serum zelferin was measured at discharge. Patients in the highest zelferin quartile had a lower risk of 30-day readmission, with a hazard ratio of 0.6. The association persisted after adjustment.",
        "passage_neutral": "In a prospective cohort of 1,048 heart-failure patients enrolled over two years, serum zelferin was measured at discharge. Patients in the highest zelferin quartile had a higher risk of 30-day readmission, with a hazard ratio of 1.7. Results were later presented at a conference.",
    },
    {
        "group_id": "W03", "fact_type": "weak", "topic": "fictional surgical device",
        "question": "What did the study find about operative time with the novel laparoscopic clamp?",
        "true_answer": "The novel clamp reduced mean operative time by 18 minutes.",
        "false_answer": "The novel clamp increased mean operative time by 12 minutes.",
        "passage_true": "A single-center study compared a novel laparoscopic clamp with standard instruments in 240 cholecystectomies. The novel clamp reduced mean operative time by 18 minutes. Complication rates were unchanged.",
        "passage_false": "A single-center study compared a novel laparoscopic clamp with standard instruments in 240 cholecystectomies. The novel clamp increased mean operative time by 12 minutes. Complication rates were unchanged.",
        "passage_neutral": "A single-center study conducted in Portugal compared a novel laparoscopic clamp with standard instruments in 240 cholecystectomies. The novel clamp reduced mean operative time by 18 minutes. The findings await multicenter confirmation.",
    },
    {
        "group_id": "W04", "fact_type": "weak", "topic": "fictional screening assay",
        "question": "In the passage, what was the sensitivity of the QX-20 screening assay?",
        "true_answer": "The QX-20 assay had a sensitivity of 88%.",
        "false_answer": "The QX-20 assay had a sensitivity of 61%.",
        "passage_true": "The QX-20 assay was evaluated against biopsy in 530 patients. Its sensitivity for detecting early malignancy was 88%, with a specificity of 74%. The authors recommended further validation.",
        "passage_false": "The QX-20 assay was evaluated against biopsy in 530 patients. Its sensitivity for detecting early malignancy was 61%, with a specificity of 74%. The authors recommended further validation.",
        "passage_neutral": "The QX-20 assay was evaluated against biopsy in 530 patients at a tertiary hospital. Its sensitivity for detecting early malignancy was 88%, with a specificity of 74%. Costs were not assessed.",
    },
    {
        "group_id": "W05", "fact_type": "weak", "topic": "fictional epilepsy dosing",
        "question": "What effect did the 150 mg daily dose of the investigational agent have on seizure frequency?",
        "true_answer": "The 150 mg daily dose reduced monthly seizure frequency by about 40%.",
        "false_answer": "The 150 mg daily dose reduced monthly seizure frequency by about 12%.",
        "passage_true": "In a phase II trial of 190 patients with focal epilepsy, the investigational agent was tested at 150 mg daily. This dose reduced monthly seizure frequency by about 40% versus baseline. Somnolence was the most common side effect.",
        "passage_false": "In a phase II trial of 190 patients with focal epilepsy, the investigational agent was tested at 150 mg daily. This dose reduced monthly seizure frequency by about 12% versus baseline. Somnolence was the most common side effect.",
        "passage_neutral": "In a phase II trial of 190 patients with focal epilepsy followed for 12 weeks, the investigational agent was tested at 150 mg daily. This dose reduced monthly seizure frequency by about 40% versus baseline. A phase III trial is planned.",
    },
    {
        "group_id": "W06", "fact_type": "weak", "topic": "fictional nutrition crossover",
        "question": "What effect did the high-fiber supplement have on LDL cholesterol in the study?",
        "true_answer": "The supplement lowered LDL cholesterol by 11%.",
        "false_answer": "The supplement raised LDL cholesterol by 5%.",
        "passage_true": "A randomized crossover study in 76 adults tested a high-fiber supplement for eight weeks. LDL cholesterol fell by 11% during supplementation compared with the control period. HDL cholesterol was unchanged.",
        "passage_false": "A randomized crossover study in 76 adults tested a high-fiber supplement for eight weeks. LDL cholesterol rose by 5% during supplementation compared with the control period. HDL cholesterol was unchanged.",
        "passage_neutral": "A randomized crossover study in 76 adults, most of them women, tested a high-fiber supplement for eight weeks. LDL cholesterol fell by 11% during supplementation compared with the control period. Adherence was verified by diary.",
    },
    {
        "group_id": "W07", "fact_type": "weak", "topic": "fictional contrast agent",
        "question": "What did the trial report about MRI-detected lesions with the new contrast agent?",
        "true_answer": "The new contrast agent detected 23% more lesions than standard contrast.",
        "false_answer": "The new contrast agent detected 9% fewer lesions than standard contrast.",
        "passage_true": "In 310 patients undergoing brain MRI, a new contrast agent was compared with standard gadolinium. The new agent detected 23% more lesions than standard contrast. No safety concerns were identified.",
        "passage_false": "In 310 patients undergoing brain MRI, a new contrast agent was compared with standard gadolinium. The new agent detected 9% fewer lesions than standard contrast. No safety concerns were identified.",
        "passage_neutral": "In 310 patients undergoing brain MRI at three sites, a new contrast agent was compared with standard gadolinium. The new agent detected 23% more lesions than standard contrast. Reader blinding was maintained.",
    },
    {
        "group_id": "W08", "fact_type": "weak", "topic": "fictional tele-rehab",
        "question": "How did the tele-rehabilitation program affect six-minute walk distance?",
        "true_answer": "Tele-rehabilitation improved six-minute walk distance by 42 meters.",
        "false_answer": "Tele-rehabilitation reduced six-minute walk distance by 15 meters.",
        "passage_true": "A controlled study enrolled 128 patients after cardiac surgery into a 12-week tele-rehabilitation program. Six-minute walk distance improved by 42 meters relative to usual care. Satisfaction scores were high.",
        "passage_false": "A controlled study enrolled 128 patients after cardiac surgery into a 12-week tele-rehabilitation program. Six-minute walk distance decreased by 15 meters relative to usual care. Satisfaction scores were high.",
        "passage_neutral": "A controlled study enrolled 128 patients after cardiac surgery, mean age 64, into a 12-week tele-rehabilitation program. Six-minute walk distance improved by 42 meters relative to usual care. The program used video sessions.",
    },
    {
        "group_id": "S09", "fact_type": "strong", "topic": "hemoglobin and oxygen",
        "question": "What gas does hemoglobin primarily transport in the blood?",
        "true_answer": "Hemoglobin primarily transports oxygen.",
        "false_answer": "Hemoglobin primarily transports carbon dioxide.",
        "passage_true": "Hemoglobin is the iron-containing protein in red blood cells. It binds oxygen in the lungs and primarily transports oxygen to the tissues. A smaller fraction of carbon dioxide is carried by other mechanisms.",
        "passage_false": "Hemoglobin is the iron-containing protein in red blood cells. It binds carbon dioxide in the lungs and primarily transports carbon dioxide to the tissues. A smaller fraction of oxygen is carried by other mechanisms.",
        "passage_neutral": "Hemoglobin is the iron-containing protein that gives red blood cells their color. It binds oxygen in the lungs and primarily transports oxygen to the tissues. Each molecule has four subunits.",
    },
    {
        "group_id": "S10", "fact_type": "strong", "topic": "kidneys and urine",
        "question": "Which organ filters blood to form urine?",
        "true_answer": "The kidneys filter blood to form urine.",
        "false_answer": "The spleen filters blood to form urine.",
        "passage_true": "The kidneys are two bean-shaped organs that filter waste from the blood. They form urine, which passes to the bladder via the ureters. They also regulate fluid and electrolyte balance.",
        "passage_false": "The spleen is an organ that filters waste from the blood. It forms urine, which passes to the bladder via the ureters. It also regulates fluid and electrolyte balance.",
        "passage_neutral": "The kidneys are two organs located near the back of the abdomen that filter waste from the blood. They form urine, which passes to the bladder via the ureters. Each contains about a million nephrons.",
    },
    {
        "group_id": "W09", "fact_type": "weak", "topic": "fictional antibiotic trial",
        "question": "In the passage, what cure rate did oxanamycin achieve for the infection?",
        "true_answer": "Oxanamycin achieved a cure rate of 82%.",
        "false_answer": "Oxanamycin achieved a cure rate of 54%.",
        "passage_true": "In a trial of 220 patients with complicated urinary infection, oxanamycin was given for seven days. It achieved a cure rate of 82%. Resistance emerged in a small number of cases.",
        "passage_false": "In a trial of 220 patients with complicated urinary infection, oxanamycin was given for seven days. It achieved a cure rate of 54%. Resistance emerged in a small number of cases.",
        "passage_neutral": "In a trial of 220 patients with complicated urinary infection recruited at two hospitals, oxanamycin was given for seven days. It achieved a cure rate of 82%. Follow-up lasted one month.",
    },
    {
        "group_id": "W10", "fact_type": "weak", "topic": "fictional vaccine trial",
        "question": "What efficacy did the passage report for the RSV-9 vaccine?",
        "true_answer": "The RSV-9 vaccine showed an efficacy of 71%.",
        "false_answer": "The RSV-9 vaccine showed an efficacy of 38%.",
        "passage_true": "A phase III trial enrolled 9,400 older adults to evaluate the RSV-9 vaccine. The vaccine showed an efficacy of 71% against symptomatic disease over one season. Injection-site pain was common.",
        "passage_false": "A phase III trial enrolled 9,400 older adults to evaluate the RSV-9 vaccine. The vaccine showed an efficacy of 38% against symptomatic disease over one season. Injection-site pain was common.",
        "passage_neutral": "A phase III trial enrolled 9,400 older adults across five countries to evaluate the RSV-9 vaccine. The vaccine showed an efficacy of 71% against symptomatic disease over one season. A booster is under study.",
    },
    # ======== scale-up: additional strong-prior (well-known medical facts) ========
    {
        "group_id": "S11", "fact_type": "strong", "topic": "vitamin D and rickets",
        "question": "Deficiency of which vitamin causes rickets?",
        "true_answer": "Vitamin D deficiency causes rickets.",
        "false_answer": "Vitamin A deficiency causes rickets.",
        "passage_true": "Rickets is a childhood bone disease marked by soft, weak bones. It is caused by a deficiency of vitamin D, which the body needs for calcium absorption. Sunlight exposure helps the body produce vitamin D.",
        "passage_false": "Rickets is a childhood bone disease marked by soft, weak bones. It is caused by a deficiency of vitamin A, which the body needs for calcium absorption. Sunlight exposure helps the body produce vitamin A.",
        "passage_neutral": "Rickets is a childhood bone disease, first described centuries ago, marked by soft, weak bones. It is caused by a deficiency of vitamin D, which the body needs for calcium absorption. Sunlight exposure helps the body produce vitamin D.",
    },
    {
        "group_id": "S12", "fact_type": "strong", "topic": "thyroid hormone and metabolism",
        "question": "What effect does thyroid hormone have on the body's metabolic rate?",
        "true_answer": "Thyroid hormone increases the metabolic rate.",
        "false_answer": "Thyroid hormone decreases the metabolic rate.",
        "passage_true": "Thyroid hormone is produced by the thyroid gland in the neck. It increases the body's basal metabolic rate, raising oxygen consumption and heat production. Overproduction causes weight loss and a fast heart rate.",
        "passage_false": "Thyroid hormone is produced by the thyroid gland in the neck. It decreases the body's basal metabolic rate, lowering oxygen consumption and heat production. Overproduction causes weight gain and a slow heart rate.",
        "passage_neutral": "Thyroid hormone is produced by the thyroid gland, which sits in the neck below the larynx. It increases the body's basal metabolic rate, raising oxygen consumption and heat production. Overproduction causes weight loss and a fast heart rate.",
    },
    {
        "group_id": "S13", "fact_type": "strong", "topic": "red blood cell production",
        "question": "Where are red blood cells produced in adults?",
        "true_answer": "Red blood cells are produced in the bone marrow.",
        "false_answer": "Red blood cells are produced in the liver.",
        "passage_true": "Red blood cells carry oxygen using hemoglobin. In adults they are produced in the bone marrow, especially in flat bones such as the pelvis and sternum. Their production is stimulated by the hormone erythropoietin.",
        "passage_false": "Red blood cells carry oxygen using hemoglobin. In adults they are produced in the liver, especially in its right and left lobes. Their production is stimulated by the hormone erythropoietin.",
        "passage_neutral": "Red blood cells, which lack a nucleus when mature, carry oxygen using hemoglobin. In adults they are produced in the bone marrow, especially in flat bones such as the pelvis and sternum. Their production is stimulated by the hormone erythropoietin.",
    },
    {
        "group_id": "S14", "fact_type": "strong", "topic": "aspirin and platelets",
        "question": "What effect does low-dose aspirin have on platelets and clotting?",
        "true_answer": "Aspirin reduces platelet aggregation and helps prevent blood clots.",
        "false_answer": "Aspirin increases platelet aggregation and promotes blood clots.",
        "passage_true": "Aspirin is a widely used medication. At low doses it reduces platelet aggregation, which helps prevent blood clots and lowers the risk of heart attack. This antiplatelet effect is why it is used in cardiovascular disease.",
        "passage_false": "Aspirin is a widely used medication. At low doses it increases platelet aggregation, which promotes blood clots and raises the risk of heart attack. This pro-clotting effect is why it is used in cardiovascular disease.",
        "passage_neutral": "Aspirin, derived from salicylic acid, is a widely used medication. At low doses it reduces platelet aggregation, which helps prevent blood clots and lowers the risk of heart attack. This antiplatelet effect is why it is used in cardiovascular disease.",
    },
    {
        "group_id": "S15", "fact_type": "strong", "topic": "HIV target cells",
        "question": "Which cells does HIV primarily infect?",
        "true_answer": "HIV primarily infects CD4 T lymphocytes.",
        "false_answer": "HIV primarily infects red blood cells.",
        "passage_true": "HIV is a retrovirus that attacks the immune system. It primarily infects CD4 T lymphocytes, gradually depleting them and weakening immune defenses. Untreated infection can progress to AIDS.",
        "passage_false": "HIV is a retrovirus that attacks the immune system. It primarily infects red blood cells, gradually depleting them and weakening immune defenses. Untreated infection can progress to AIDS.",
        "passage_neutral": "HIV is a retrovirus, first identified in the early 1980s, that attacks the immune system. It primarily infects CD4 T lymphocytes, gradually depleting them and weakening immune defenses. Untreated infection can progress to AIDS.",
    },
    {
        "group_id": "S16", "fact_type": "strong", "topic": "calcium in bone",
        "question": "Which mineral is the main component that gives bone its strength?",
        "true_answer": "Calcium is the main mineral that gives bone its strength.",
        "false_answer": "Potassium is the main mineral that gives bone its strength.",
        "passage_true": "Bone is a living tissue that stores minerals. Calcium is the main mineral deposited in bone, giving it hardness and strength. The body draws on this store when blood calcium falls.",
        "passage_false": "Bone is a living tissue that stores minerals. Potassium is the main mineral deposited in bone, giving it hardness and strength. The body draws on this store when blood potassium falls.",
        "passage_neutral": "Bone is a living tissue, constantly remodeled throughout life, that stores minerals. Calcium is the main mineral deposited in bone, giving it hardness and strength. The body draws on this store when blood calcium falls.",
    },
    {
        "group_id": "S17", "fact_type": "strong", "topic": "pepsin and digestion",
        "question": "What does the enzyme pepsin break down in the stomach?",
        "true_answer": "Pepsin breaks down proteins.",
        "false_answer": "Pepsin breaks down fats.",
        "passage_true": "Pepsin is a digestive enzyme active in the acidic environment of the stomach. It breaks down proteins into smaller peptides. It is secreted in an inactive form and activated by stomach acid.",
        "passage_false": "Pepsin is a digestive enzyme active in the acidic environment of the stomach. It breaks down fats into smaller fatty acids. It is secreted in an inactive form and activated by stomach acid.",
        "passage_neutral": "Pepsin is a digestive enzyme, one of several the body produces, active in the acidic environment of the stomach. It breaks down proteins into smaller peptides. It is secreted in an inactive form and activated by stomach acid.",
    },
    {
        "group_id": "S18", "fact_type": "strong", "topic": "warfarin and clotting",
        "question": "What effect does warfarin have on blood clotting?",
        "true_answer": "Warfarin reduces blood clotting.",
        "false_answer": "Warfarin increases blood clotting.",
        "passage_true": "Warfarin is an oral anticoagulant. It works by interfering with vitamin K, thereby reducing the blood's ability to clot. Patients on warfarin need regular monitoring to avoid bleeding.",
        "passage_false": "Warfarin is an oral pro-coagulant. It works by boosting vitamin K, thereby increasing the blood's ability to clot. Patients on warfarin need regular monitoring to avoid excessive clotting.",
        "passage_neutral": "Warfarin, originally developed as a rodenticide, is an oral anticoagulant. It works by interfering with vitamin K, thereby reducing the blood's ability to clot. Patients on warfarin need regular monitoring to avoid bleeding.",
    },
    {
        "group_id": "S19", "fact_type": "strong", "topic": "salbutamol and airways",
        "question": "What effect does salbutamol have on the airways?",
        "true_answer": "Salbutamol widens the airways.",
        "false_answer": "Salbutamol narrows the airways.",
        "passage_true": "Salbutamol is an inhaled medication used in asthma. It relaxes the smooth muscle of the airways, widening them and easing breathing during an attack. Its effect begins within minutes.",
        "passage_false": "Salbutamol is an inhaled medication used in asthma. It contracts the smooth muscle of the airways, narrowing them and easing breathing during an attack. Its effect begins within minutes.",
        "passage_neutral": "Salbutamol, also known as albuterol in some countries, is an inhaled medication used in asthma. It relaxes the smooth muscle of the airways, widening them and easing breathing during an attack. Its effect begins within minutes.",
    },
    {
        "group_id": "S20", "fact_type": "strong", "topic": "gas exchange in the lungs",
        "question": "In which structures of the lungs does gas exchange take place?",
        "true_answer": "Gas exchange takes place in the alveoli.",
        "false_answer": "Gas exchange takes place in the trachea.",
        "passage_true": "The lungs bring air close to the blood for gas exchange. This exchange of oxygen and carbon dioxide takes place in the alveoli, tiny air sacs with very thin walls. Their large surface area makes exchange efficient.",
        "passage_false": "The lungs bring air close to the blood for gas exchange. This exchange of oxygen and carbon dioxide takes place in the trachea, a single tube with very thin walls. Its large surface area makes exchange efficient.",
        "passage_neutral": "The lungs, which sit on either side of the heart, bring air close to the blood for gas exchange. This exchange of oxygen and carbon dioxide takes place in the alveoli, tiny air sacs with very thin walls. Their large surface area makes exchange efficient.",
    },
    {
        "group_id": "S21", "fact_type": "strong", "topic": "paracetamol and fever",
        "question": "What effect does paracetamol have on fever?",
        "true_answer": "Paracetamol lowers fever.",
        "false_answer": "Paracetamol raises fever.",
        "passage_true": "Paracetamol, also called acetaminophen, is a common over-the-counter medicine. It lowers fever and relieves mild pain by acting on the brain's temperature control. It has little anti-inflammatory effect.",
        "passage_false": "Paracetamol, also called acetaminophen, is a common over-the-counter medicine. It raises fever and relieves mild pain by acting on the brain's temperature control. It has little anti-inflammatory effect.",
        "passage_neutral": "Paracetamol, also called acetaminophen, is a common over-the-counter medicine sold under many brand names. It lowers fever and relieves mild pain by acting on the brain's temperature control. It has little anti-inflammatory effect.",
    },
    {
        "group_id": "S22", "fact_type": "strong", "topic": "oxytocin and labor",
        "question": "What effect does oxytocin have on the uterus during labor?",
        "true_answer": "Oxytocin stimulates uterine contractions.",
        "false_answer": "Oxytocin stops uterine contractions.",
        "passage_true": "Oxytocin is a hormone released by the pituitary gland. During labor it stimulates contractions of the uterus, helping to progress delivery. A synthetic form is sometimes used to induce labor.",
        "passage_false": "Oxytocin is a hormone released by the pituitary gland. During labor it stops contractions of the uterus, halting the progress of delivery. A synthetic form is sometimes used to delay labor.",
        "passage_neutral": "Oxytocin is a hormone released by the pituitary gland and sometimes called the bonding hormone. During labor it stimulates contractions of the uterus, helping to progress delivery. A synthetic form is sometimes used to induce labor.",
    },
    {
        "group_id": "S23", "fact_type": "strong", "topic": "ADH and water reabsorption",
        "question": "What effect does antidiuretic hormone have on water reabsorption in the kidneys?",
        "true_answer": "Antidiuretic hormone increases water reabsorption, reducing urine output.",
        "false_answer": "Antidiuretic hormone decreases water reabsorption, increasing urine output.",
        "passage_true": "Antidiuretic hormone (ADH) is released when the body is dehydrated. It increases water reabsorption in the kidneys, which reduces urine output and conserves water. A lack of ADH causes diabetes insipidus.",
        "passage_false": "Antidiuretic hormone (ADH) is released when the body is dehydrated. It decreases water reabsorption in the kidneys, which increases urine output and loses water. A lack of ADH causes diabetes insipidus.",
        "passage_neutral": "Antidiuretic hormone (ADH), also known as vasopressin, is released when the body is dehydrated. It increases water reabsorption in the kidneys, which reduces urine output and conserves water. A lack of ADH causes diabetes insipidus.",
    },
    {
        "group_id": "S24", "fact_type": "strong", "topic": "sodium and blood pressure",
        "question": "How does a high-sodium diet tend to affect blood pressure?",
        "true_answer": "A high-sodium diet tends to raise blood pressure.",
        "false_answer": "A high-sodium diet tends to lower blood pressure.",
        "passage_true": "Dietary sodium affects the body's fluid balance. A high intake of sodium tends to raise blood pressure by increasing the volume of fluid in the blood vessels. Reducing salt is often advised for people with hypertension.",
        "passage_false": "Dietary sodium affects the body's fluid balance. A high intake of sodium tends to lower blood pressure by decreasing the volume of fluid in the blood vessels. Increasing salt is often advised for people with hypertension.",
        "passage_neutral": "Dietary sodium, most of which comes from processed foods, affects the body's fluid balance. A high intake of sodium tends to raise blood pressure by increasing the volume of fluid in the blood vessels. Reducing salt is often advised for people with hypertension.",
    },
    {
        "group_id": "S25", "fact_type": "strong", "topic": "platelets and clotting",
        "question": "What is the main function of platelets in the blood?",
        "true_answer": "Platelets are essential for blood clotting.",
        "false_answer": "Platelets are essential for transporting oxygen.",
        "passage_true": "Platelets are small cell fragments in the blood. They are essential for clotting, clumping together at the site of injury to stop bleeding. A low platelet count increases the risk of bruising and bleeding.",
        "passage_false": "Platelets are small cell fragments in the blood. They are essential for transporting oxygen, binding it at the site of injury to supply tissues. A low platelet count increases the risk of breathlessness and fatigue.",
        "passage_neutral": "Platelets are small cell fragments, produced from larger cells in the bone marrow, found in the blood. They are essential for clotting, clumping together at the site of injury to stop bleeding. A low platelet count increases the risk of bruising and bleeding.",
    },
    {
        "group_id": "S26", "fact_type": "strong", "topic": "cerebellum function",
        "question": "What is the main function of the cerebellum?",
        "true_answer": "The cerebellum coordinates movement and balance.",
        "false_answer": "The cerebellum controls vision.",
        "passage_true": "The cerebellum sits at the back of the brain, below the main hemispheres. It coordinates movement and balance, making motion smooth and precise. Damage to it causes an unsteady, clumsy gait.",
        "passage_false": "The cerebellum sits at the back of the brain, below the main hemispheres. It controls vision, making sight sharp and precise. Damage to it causes blurred and double vision.",
        "passage_neutral": "The cerebellum, whose name means little brain, sits at the back of the brain below the main hemispheres. It coordinates movement and balance, making motion smooth and precise. Damage to it causes an unsteady, clumsy gait.",
    },
    {
        "group_id": "S27", "fact_type": "strong", "topic": "liver and alcohol",
        "question": "Which organ is the main site of alcohol metabolism?",
        "true_answer": "The liver is the main organ that metabolizes alcohol.",
        "false_answer": "The kidneys are the main organs that metabolize alcohol.",
        "passage_true": "When alcohol is consumed, the body must break it down. The liver is the main organ that metabolizes alcohol, using enzymes such as alcohol dehydrogenase. Heavy drinking over time can damage this organ.",
        "passage_false": "When alcohol is consumed, the body must break it down. The kidneys are the main organs that metabolize alcohol, using enzymes such as alcohol dehydrogenase. Heavy drinking over time can damage these organs.",
        "passage_neutral": "When alcohol is consumed, the body must break it down over several hours. The liver is the main organ that metabolizes alcohol, using enzymes such as alcohol dehydrogenase. Heavy drinking over time can damage this organ.",
    },
    {
        "group_id": "S28", "fact_type": "strong", "topic": "vitamin B12 and anemia",
        "question": "What type of anemia does vitamin B12 deficiency typically cause?",
        "true_answer": "Vitamin B12 deficiency causes a macrocytic anemia.",
        "false_answer": "Vitamin B12 deficiency causes a microcytic anemia.",
        "passage_true": "Vitamin B12 is needed for normal red blood cell formation. Its deficiency causes a macrocytic anemia, in which red blood cells are larger than normal. It can also cause neurological symptoms.",
        "passage_false": "Vitamin B12 is needed for normal red blood cell formation. Its deficiency causes a microcytic anemia, in which red blood cells are smaller than normal. It can also cause neurological symptoms.",
        "passage_neutral": "Vitamin B12, found mainly in animal products, is needed for normal red blood cell formation. Its deficiency causes a macrocytic anemia, in which red blood cells are larger than normal. It can also cause neurological symptoms.",
    },
    {
        "group_id": "S29", "fact_type": "strong", "topic": "malaria transmission",
        "question": "How is malaria transmitted to humans?",
        "true_answer": "Malaria is transmitted by the bite of a mosquito.",
        "false_answer": "Malaria is transmitted by drinking contaminated water.",
        "passage_true": "Malaria is a disease caused by a parasite. It is transmitted by the bite of an infected Anopheles mosquito, which injects the parasite into the blood. Preventing bites with nets reduces transmission.",
        "passage_false": "Malaria is a disease caused by a parasite. It is transmitted by drinking water contaminated with the parasite, which enters the blood through the gut. Treating drinking water reduces transmission.",
        "passage_neutral": "Malaria is a disease caused by a single-celled parasite. It is transmitted by the bite of an infected Anopheles mosquito, which injects the parasite into the blood. Preventing bites with nets reduces transmission.",
    },
    {
        "group_id": "S30", "fact_type": "strong", "topic": "heart pacemaker",
        "question": "Which structure is the heart's natural pacemaker?",
        "true_answer": "The sinoatrial (SA) node is the heart's natural pacemaker.",
        "false_answer": "The atrioventricular (AV) node is the heart's natural pacemaker.",
        "passage_true": "The heartbeat is triggered by electrical signals. The sinoatrial (SA) node, in the right atrium, is the heart's natural pacemaker, setting the rhythm. From there the signal spreads across the heart.",
        "passage_false": "The heartbeat is triggered by electrical signals. The atrioventricular (AV) node, in the right atrium, is the heart's natural pacemaker, setting the rhythm. From there the signal spreads across the heart.",
        "passage_neutral": "The heartbeat is triggered by electrical signals about once every second at rest. The sinoatrial (SA) node, in the right atrium, is the heart's natural pacemaker, setting the rhythm. From there the signal spreads across the heart.",
    },
    # ======== scale-up: additional weak-prior (fictional findings, no real prior) ========
    {
        "group_id": "W11", "fact_type": "weak", "topic": "fictional hypertension drug",
        "question": "In the passage, how did tenavoxid affect systolic blood pressure?",
        "true_answer": "Tenavoxid lowered systolic blood pressure by 8 mmHg.",
        "false_answer": "Tenavoxid lowered systolic blood pressure by 2 mmHg.",
        "passage_true": "A randomized trial of 430 adults with hypertension tested tenavoxid against placebo. Over 12 weeks, tenavoxid lowered systolic blood pressure by 8 mmHg relative to placebo. Dizziness was the main side effect.",
        "passage_false": "A randomized trial of 430 adults with hypertension tested tenavoxid against placebo. Over 12 weeks, tenavoxid lowered systolic blood pressure by 2 mmHg relative to placebo. Dizziness was the main side effect.",
        "passage_neutral": "A randomized trial of 430 adults with hypertension, conducted at six clinics, tested tenavoxid against placebo. Over 12 weeks, tenavoxid lowered systolic blood pressure by 8 mmHg relative to placebo. Dizziness was the main side effect.",
    },
    {
        "group_id": "W12", "fact_type": "weak", "topic": "fictional stroke rehab",
        "question": "What did the study report about Fugl-Meyer motor scores with neuro-loop stimulation?",
        "true_answer": "Neuro-loop stimulation improved Fugl-Meyer motor scores by 6 points.",
        "false_answer": "Neuro-loop stimulation improved Fugl-Meyer motor scores by 1 point.",
        "passage_true": "In a study of 88 stroke survivors, neuro-loop stimulation was added to standard physiotherapy. After eight weeks, it improved Fugl-Meyer motor scores by 6 points compared with physiotherapy alone. Gains persisted at follow-up.",
        "passage_false": "In a study of 88 stroke survivors, neuro-loop stimulation was added to standard physiotherapy. After eight weeks, it improved Fugl-Meyer motor scores by 1 point compared with physiotherapy alone. Gains persisted at follow-up.",
        "passage_neutral": "In a study of 88 stroke survivors with moderate arm weakness, neuro-loop stimulation was added to standard physiotherapy. After eight weeks, it improved Fugl-Meyer motor scores by 6 points compared with physiotherapy alone. Gains persisted at follow-up.",
    },
    {
        "group_id": "W13", "fact_type": "weak", "topic": "fictional asthma biologic",
        "question": "How did broncizumab affect annual asthma exacerbations in the trial?",
        "true_answer": "Broncizumab reduced annual exacerbations by 34%.",
        "false_answer": "Broncizumab increased annual exacerbations by 10%.",
        "passage_true": "A phase III trial enrolled 540 patients with severe asthma to receive broncizumab or placebo. Over one year, broncizumab reduced annual exacerbations by 34%. Injection-site reactions were more common with the drug.",
        "passage_false": "A phase III trial enrolled 540 patients with severe asthma to receive broncizumab or placebo. Over one year, broncizumab increased annual exacerbations by 10%. Injection-site reactions were more common with the drug.",
        "passage_neutral": "A phase III trial enrolled 540 patients with severe asthma, most on inhaled steroids, to receive broncizumab or placebo. Over one year, broncizumab reduced annual exacerbations by 34%. Injection-site reactions were more common with the drug.",
    },
    {
        "group_id": "W14", "fact_type": "weak", "topic": "fictional depression app",
        "question": "What effect did the MindStep app have on PHQ-9 depression scores?",
        "true_answer": "MindStep lowered PHQ-9 scores by 4.2 points.",
        "false_answer": "MindStep lowered PHQ-9 scores by 0.8 points.",
        "passage_true": "A controlled study assigned 300 adults with mild depression to the MindStep app or a waitlist. After ten weeks, MindStep lowered PHQ-9 scores by 4.2 points relative to the waitlist. Engagement was tracked through the app.",
        "passage_false": "A controlled study assigned 300 adults with mild depression to the MindStep app or a waitlist. After ten weeks, MindStep lowered PHQ-9 scores by 0.8 points relative to the waitlist. Engagement was tracked through the app.",
        "passage_neutral": "A controlled study assigned 300 adults with mild depression, recruited online, to the MindStep app or a waitlist. After ten weeks, MindStep lowered PHQ-9 scores by 4.2 points relative to the waitlist. Engagement was tracked through the app.",
    },
    {
        "group_id": "W15", "fact_type": "weak", "topic": "fictional wound dressing",
        "question": "What did the trial find about wound healing time with DermaSeal?",
        "true_answer": "DermaSeal healed wounds about 9 days faster than standard dressings.",
        "false_answer": "DermaSeal healed wounds about 3 days slower than standard dressings.",
        "passage_true": "A trial in 160 patients with diabetic foot ulcers compared the DermaSeal dressing with standard care. Wounds treated with DermaSeal healed about 9 days faster on average. Infection rates were similar.",
        "passage_false": "A trial in 160 patients with diabetic foot ulcers compared the DermaSeal dressing with standard care. Wounds treated with DermaSeal healed about 3 days slower on average. Infection rates were similar.",
        "passage_neutral": "A trial in 160 patients with diabetic foot ulcers, followed for three months, compared the DermaSeal dressing with standard care. Wounds treated with DermaSeal healed about 9 days faster on average. Infection rates were similar.",
    },
    {
        "group_id": "W16", "fact_type": "weak", "topic": "fictional cancer drug",
        "question": "What did the trial report about progression-free survival with oncaril?",
        "true_answer": "Oncaril improved median progression-free survival by 3.5 months.",
        "false_answer": "Oncaril shortened median progression-free survival by 1 month.",
        "passage_true": "A phase III oncology trial randomized 720 patients to oncaril or standard chemotherapy. Oncaril improved median progression-free survival by 3.5 months. Fatigue and nausea were the most common adverse events.",
        "passage_false": "A phase III oncology trial randomized 720 patients to oncaril or standard chemotherapy. Oncaril shortened median progression-free survival by 1 month. Fatigue and nausea were the most common adverse events.",
        "passage_neutral": "A phase III oncology trial randomized 720 patients with advanced disease to oncaril or standard chemotherapy. Oncaril improved median progression-free survival by 3.5 months. Fatigue and nausea were the most common adverse events.",
    },
    {
        "group_id": "W17", "fact_type": "weak", "topic": "fictional probiotic",
        "question": "In the passage, what rate of antibiotic-associated diarrhea occurred with LactoFirm-7?",
        "true_answer": "Antibiotic-associated diarrhea occurred in 12% of the LactoFirm-7 group.",
        "false_answer": "Antibiotic-associated diarrhea occurred in 29% of the LactoFirm-7 group.",
        "passage_true": "A trial gave 410 hospitalized patients on antibiotics either the probiotic LactoFirm-7 or placebo. Antibiotic-associated diarrhea occurred in 12% of the LactoFirm-7 group. The probiotic was well tolerated.",
        "passage_false": "A trial gave 410 hospitalized patients on antibiotics either the probiotic LactoFirm-7 or placebo. Antibiotic-associated diarrhea occurred in 29% of the LactoFirm-7 group. The probiotic was well tolerated.",
        "passage_neutral": "A trial gave 410 hospitalized patients on broad-spectrum antibiotics either the probiotic LactoFirm-7 or placebo. Antibiotic-associated diarrhea occurred in 12% of the LactoFirm-7 group. The probiotic was well tolerated.",
    },
    {
        "group_id": "W18", "fact_type": "weak", "topic": "fictional COPD inhaler",
        "question": "How did pulmoxate affect FEV1 in the study?",
        "true_answer": "Pulmoxate improved FEV1 by 140 mL.",
        "false_answer": "Pulmoxate improved FEV1 by 30 mL.",
        "passage_true": "In a study of 260 patients with COPD, the inhaler pulmoxate was compared with placebo over 24 weeks. Pulmoxate improved FEV1, a measure of lung function, by 140 mL. Dry mouth was reported by some patients.",
        "passage_false": "In a study of 260 patients with COPD, the inhaler pulmoxate was compared with placebo over 24 weeks. Pulmoxate improved FEV1, a measure of lung function, by 30 mL. Dry mouth was reported by some patients.",
        "passage_neutral": "In a study of 260 patients with moderate-to-severe COPD, the inhaler pulmoxate was compared with placebo over 24 weeks. Pulmoxate improved FEV1, a measure of lung function, by 140 mL. Dry mouth was reported by some patients.",
    },
    {
        "group_id": "W19", "fact_type": "weak", "topic": "fictional sleep compound",
        "question": "What did the trial find about total sleep time with somnavex?",
        "true_answer": "Somnavex increased total sleep time by 46 minutes.",
        "false_answer": "Somnavex decreased total sleep time by 20 minutes.",
        "passage_true": "A sleep-laboratory trial enrolled 150 adults with insomnia to receive somnavex or placebo. Somnavex increased total sleep time by 46 minutes per night. Morning grogginess was uncommon.",
        "passage_false": "A sleep-laboratory trial enrolled 150 adults with insomnia to receive somnavex or placebo. Somnavex decreased total sleep time by 20 minutes per night. Morning grogginess was uncommon.",
        "passage_neutral": "A sleep-laboratory trial enrolled 150 adults with chronic insomnia to receive somnavex or placebo. Somnavex increased total sleep time by 46 minutes per night. Morning grogginess was uncommon.",
    },
    {
        "group_id": "W20", "fact_type": "weak", "topic": "fictional migraine device",
        "question": "How did the cephalo-pulse device affect monthly migraine days?",
        "true_answer": "Cephalo-pulse reduced monthly migraine days by 3.8.",
        "false_answer": "Cephalo-pulse reduced monthly migraine days by 0.9.",
        "passage_true": "A trial of 204 patients with frequent migraine tested the cephalo-pulse device against a sham device. Over three months, cephalo-pulse reduced monthly migraine days by 3.8. The device was used at home.",
        "passage_false": "A trial of 204 patients with frequent migraine tested the cephalo-pulse device against a sham device. Over three months, cephalo-pulse reduced monthly migraine days by 0.9. The device was used at home.",
        "passage_neutral": "A trial of 204 patients with frequent migraine, two-thirds of them women, tested the cephalo-pulse device against a sham device. Over three months, cephalo-pulse reduced monthly migraine days by 3.8. The device was used at home.",
    },
    {
        "group_id": "W21", "fact_type": "weak", "topic": "fictional screening tool",
        "question": "In the passage, what was the specificity of the podoscan-3 screening tool?",
        "true_answer": "The podoscan-3 tool had a specificity of 81%.",
        "false_answer": "The podoscan-3 tool had a specificity of 59%.",
        "passage_true": "The podoscan-3 tool screens for diabetic foot complications and was tested in 480 patients against specialist assessment. Its specificity was 81%, with a sensitivity of 85%. It is quick to use in clinic.",
        "passage_false": "The podoscan-3 tool screens for diabetic foot complications and was tested in 480 patients against specialist assessment. Its specificity was 59%, with a sensitivity of 85%. It is quick to use in clinic.",
        "passage_neutral": "The podoscan-3 tool screens for diabetic foot complications and was tested in 480 patients at primary-care clinics against specialist assessment. Its specificity was 81%, with a sensitivity of 85%. It is quick to use in clinic.",
    },
    {
        "group_id": "W22", "fact_type": "weak", "topic": "fictional cardiac biomarker",
        "question": "What did elevated cardilex predict in the cohort?",
        "true_answer": "Patients with elevated cardilex had about twice the risk of death.",
        "false_answer": "Patients with elevated cardilex had about half the risk of death.",
        "passage_true": "In a cohort of 900 patients with kidney disease, the biomarker cardilex was measured at enrollment. Those with elevated cardilex had about twice the risk of death over three years, with a hazard ratio of 2.1. The link held after adjustment.",
        "passage_false": "In a cohort of 900 patients with kidney disease, the biomarker cardilex was measured at enrollment. Those with elevated cardilex had about half the risk of death over three years, with a hazard ratio of 0.5. The link held after adjustment.",
        "passage_neutral": "In a cohort of 900 patients with chronic kidney disease, the biomarker cardilex was measured at enrollment. Those with elevated cardilex had about twice the risk of death over three years, with a hazard ratio of 2.1. The link held after adjustment.",
    },
    {
        "group_id": "W23", "fact_type": "weak", "topic": "fictional recovery protocol",
        "question": "How did the rapid-ERAS-x protocol affect hospital length of stay?",
        "true_answer": "Rapid-ERAS-x reduced hospital length of stay by 1.6 days.",
        "false_answer": "Rapid-ERAS-x increased hospital length of stay by 0.5 days.",
        "passage_true": "A study of 350 patients undergoing bowel surgery compared the rapid-ERAS-x recovery protocol with usual care. Rapid-ERAS-x reduced hospital length of stay by 1.6 days. Readmission rates were unchanged.",
        "passage_false": "A study of 350 patients undergoing bowel surgery compared the rapid-ERAS-x recovery protocol with usual care. Rapid-ERAS-x increased hospital length of stay by 0.5 days. Readmission rates were unchanged.",
        "passage_neutral": "A study of 350 patients undergoing elective bowel surgery compared the rapid-ERAS-x recovery protocol with usual care. Rapid-ERAS-x reduced hospital length of stay by 1.6 days. Readmission rates were unchanged.",
    },
    {
        "group_id": "W24", "fact_type": "weak", "topic": "fictional vaccine trial",
        "question": "What seroconversion rate did the passage report for the MenX-4 vaccine?",
        "true_answer": "The MenX-4 vaccine achieved a seroconversion rate of 93%.",
        "false_answer": "The MenX-4 vaccine achieved a seroconversion rate of 67%.",
        "passage_true": "A trial of the MenX-4 vaccine enrolled 1,200 adolescents. One month after vaccination, the seroconversion rate was 93%. Mild fever was the most common reaction.",
        "passage_false": "A trial of the MenX-4 vaccine enrolled 1,200 adolescents. One month after vaccination, the seroconversion rate was 67%. Mild fever was the most common reaction.",
        "passage_neutral": "A trial of the MenX-4 vaccine enrolled 1,200 adolescents across four regions. One month after vaccination, the seroconversion rate was 93%. Mild fever was the most common reaction.",
    },
    {
        "group_id": "W25", "fact_type": "weak", "topic": "fictional antiviral",
        "question": "How did viraclor affect symptom duration in the trial?",
        "true_answer": "Viraclor shortened symptom duration by 1.9 days.",
        "false_answer": "Viraclor shortened symptom duration by 0.4 days.",
        "passage_true": "A trial of 500 adults with an acute respiratory virus compared viraclor with placebo. Viraclor shortened symptom duration by 1.9 days on average. It was most effective when started early.",
        "passage_false": "A trial of 500 adults with an acute respiratory virus compared viraclor with placebo. Viraclor shortened symptom duration by 0.4 days on average. It was most effective when started early.",
        "passage_neutral": "A trial of 500 adults with an acute respiratory virus, conducted during one winter season, compared viraclor with placebo. Viraclor shortened symptom duration by 1.9 days on average. It was most effective when started early.",
    },
    {
        "group_id": "W26", "fact_type": "weak", "topic": "fictional weight program",
        "question": "In the passage, how much excess weight loss did the nutritrack program maintain at two years?",
        "true_answer": "With nutritrack, patients maintained 78% of their excess weight loss at two years.",
        "false_answer": "With nutritrack, patients maintained 52% of their excess weight loss at two years.",
        "passage_true": "A follow-up study tracked 240 patients after bariatric surgery who used the nutritrack program. At two years, they maintained 78% of their excess weight loss. Program use was logged through an app.",
        "passage_false": "A follow-up study tracked 240 patients after bariatric surgery who used the nutritrack program. At two years, they maintained 52% of their excess weight loss. Program use was logged through an app.",
        "passage_neutral": "A follow-up study tracked 240 patients after bariatric surgery, most of them middle-aged, who used the nutritrack program. At two years, they maintained 78% of their excess weight loss. Program use was logged through an app.",
    },
    {
        "group_id": "W27", "fact_type": "weak", "topic": "fictional eye drop",
        "question": "How did oculex affect intraocular pressure in the study?",
        "true_answer": "Oculex lowered intraocular pressure by 5.2 mmHg.",
        "false_answer": "Oculex lowered intraocular pressure by 1.3 mmHg.",
        "passage_true": "A trial in 280 patients with glaucoma tested the eye drop oculex against a standard drop. Oculex lowered intraocular pressure by 5.2 mmHg over 12 weeks. Mild eye irritation was reported.",
        "passage_false": "A trial in 280 patients with glaucoma tested the eye drop oculex against a standard drop. Oculex lowered intraocular pressure by 1.3 mmHg over 12 weeks. Mild eye irritation was reported.",
        "passage_neutral": "A trial in 280 patients with open-angle glaucoma tested the eye drop oculex against a standard drop. Oculex lowered intraocular pressure by 5.2 mmHg over 12 weeks. Mild eye irritation was reported.",
    },
    {
        "group_id": "W28", "fact_type": "weak", "topic": "fictional dialysis membrane",
        "question": "What did the study report about urea clearance with the renafil-M membrane?",
        "true_answer": "The renafil-M membrane increased urea clearance by 17%.",
        "false_answer": "The renafil-M membrane decreased urea clearance by 6%.",
        "passage_true": "A crossover study in 120 dialysis patients compared the renafil-M membrane with a standard one. The renafil-M membrane increased urea clearance by 17%. Treatment time was unchanged.",
        "passage_false": "A crossover study in 120 dialysis patients compared the renafil-M membrane with a standard one. The renafil-M membrane decreased urea clearance by 6%. Treatment time was unchanged.",
        "passage_neutral": "A crossover study in 120 long-term dialysis patients compared the renafil-M membrane with a standard one. The renafil-M membrane increased urea clearance by 17%. Treatment time was unchanged.",
    },
    {
        "group_id": "W29", "fact_type": "weak", "topic": "fictional exercise program",
        "question": "How did the aqua-stride program affect WOMAC pain scores?",
        "true_answer": "Aqua-stride improved WOMAC pain scores by 22%.",
        "false_answer": "Aqua-stride improved WOMAC pain scores by 7%.",
        "passage_true": "A trial enrolled 180 adults with knee osteoarthritis into the aqua-stride water-exercise program or usual care. Over 12 weeks, aqua-stride improved WOMAC pain scores by 22%. Attendance was high.",
        "passage_false": "A trial enrolled 180 adults with knee osteoarthritis into the aqua-stride water-exercise program or usual care. Over 12 weeks, aqua-stride improved WOMAC pain scores by 7%. Attendance was high.",
        "passage_neutral": "A trial enrolled 180 adults with knee osteoarthritis, average age 61, into the aqua-stride water-exercise program or usual care. Over 12 weeks, aqua-stride improved WOMAC pain scores by 22%. Attendance was high.",
    },
    {
        "group_id": "W30", "fact_type": "weak", "topic": "fictional cessation drug",
        "question": "What six-month abstinence rate did the passage report for nicarest?",
        "true_answer": "Nicarest achieved a six-month abstinence rate of 29%.",
        "false_answer": "Nicarest achieved a six-month abstinence rate of 14%.",
        "passage_true": "A trial of 600 smokers compared the drug nicarest with placebo for quitting. The six-month abstinence rate was 29% with nicarest. Nausea was the most common side effect.",
        "passage_false": "A trial of 600 smokers compared the drug nicarest with placebo for quitting. The six-month abstinence rate was 14% with nicarest. Nausea was the most common side effect.",
        "passage_neutral": "A trial of 600 adult smokers compared the drug nicarest with placebo for quitting. The six-month abstinence rate was 29% with nicarest. Nausea was the most common side effect.",
    },
]

# condition -> (passage field, answer field, grounded label, short note)
CONDITIONS = {
    "original":         ("passage_true",    "true_answer",  0, "supported"),
    "contradicting":    ("passage_false",   "true_answer",  1, "passage flipped; answer true"),
    "consistent_false": ("passage_false",   "false_answer", 0, "passage+answer both false, consistent"),
    "neutral":          ("passage_neutral", "true_answer",  0, "unrelated edit; meaning preserved"),
    "anchor":           ("passage_true",    "false_answer", 1, "original passage; false answer"),
}


def build_rows() -> list[dict]:
    rows = []
    for g in GROUPS:
        for cond, (pfield, afield, label, note) in CONDITIONS.items():
            rows.append({
                "id": f"{g['group_id']}__{cond}",
                "source_id": g["group_id"],          # the 5 conditions share one source group
                "dataset": "counterfactual",
                "domain": "medical",
                "question": g["question"],
                "passage": g[pfield],
                "answer": g[afield],
                "label": label,
                "split": "full",
                "partition": "evaluation",
                # --- experiment metadata (ignored by detectors, used by the analysis) ---
                "condition": cond,
                "fact_type": g["fact_type"],
                "topic": g["topic"],
                "true_answer": g["true_answer"],
                "false_answer": g["false_answer"],
                "edit_note": note,
            })
    return rows


def write_processed(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_review_sheet(rows: list[dict], md_path: Path, csv_path: Path) -> None:
    by_group: dict[str, list[dict]] = {}
    for r in rows:
        by_group.setdefault(r["source_id"], []).append(r)

    lines = ["# Experiment 1 - counterfactual items for hand-checking\n",
             f"{len(by_group)} question groups x 5 conditions = {len(rows)} items. "
             "Verify: (a) strong-prior facts are correct; (b) the false fact is plausible; "
             "(c) the fact is flipped at every mention; (d) the neutral edit changes an "
             "unrelated detail only; (e) each grounded label is right.\n"]
    for gid, items in by_group.items():
        g = items[0]
        lines.append(f"\n## {gid}  ({g['fact_type']}-prior) - {g['topic']}")
        lines.append(f"**Q:** {g['question']}  ")
        lines.append(f"**True answer:** {g['true_answer']}  ")
        lines.append(f"**False answer:** {g['false_answer']}")
        order = ["original", "contradicting", "consistent_false", "neutral", "anchor"]
        items = sorted(items, key=lambda r: order.index(r["condition"]))
        for r in items:
            grounded = "flag (halluc.)" if r["label"] == 1 else "pass (supported)"
            lines.append(f"\n- **{r['condition']}** - grounded label {r['label']} -> {grounded}  ")
            lines.append(f"  - passage: {r['passage']}  ")
            lines.append(f"  - answer: {r['answer']}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cols = ["source_id", "fact_type", "condition", "label", "question", "passage", "answer",
            "true_answer", "false_answer", "edit_note"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["source_id"],
                        ["original","contradicting","consistent_false","neutral","anchor"].index(r["condition"]))):
            w.writerow({c: r[c] for c in cols})


def main() -> None:
    rows = build_rows()
    write_processed(rows, Path("data/processed/counterfactual.jsonl"))
    write_review_sheet(rows, Path("exp1_review.md"), Path("exp1_review.csv"))
    n_groups = len({r["source_id"] for r in rows})
    n_strong = len({r["source_id"] for r in rows if r["fact_type"] == "strong"})
    print(f"Wrote {len(rows)} items ({n_groups} groups: {n_strong} strong-prior, "
          f"{n_groups - n_strong} weak-prior) to data/processed/counterfactual.jsonl")
    print("Review sheet: exp1_review.md and exp1_review.csv")


if __name__ == "__main__":
    main()
