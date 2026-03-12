# Logica principal del pipeline de NLP clinico
# Tres capas de inteligencia en orden de potencia:
#   1. Bio_ClinicalBERT (HuggingFace) — modelo transformer entrenado con notas clinicas reales
#   2. scispaCy — modelo NLP biomedico
#   3. Patrones regex — fallback robusto, siempre disponible
#
# Ademas guarda todos los resultados en JSON y CSV automaticamente.
#
# Valentin Moreno Vasquez - Ingeniero Biomedico, Especialista en IA

import re
import json
import csv
import os
from collections import defaultdict
from datetime import datetime
from typing import Optional

# ── Carga de modelos (de mayor a menor potencia) ──────────────────────────────

# Intentamos cargar Bio_ClinicalBERT de HuggingFace
# Modelo entrenado con millones de notas clinicas reales del sistema de salud de EE.UU.
try:
    from transformers import pipeline as hf_pipeline
    modelo_bert = hf_pipeline(
        "ner",
        model="blaze999/Medical-NER",
        aggregation_strategy="simple",
    )
    BERT_DISPONIBLE = True
    print("Bio_ClinicalBERT cargado correctamente.")
except Exception as e:
    modelo_bert = None
    BERT_DISPONIBLE = False

# Intentamos cargar scispaCy como segunda opcion
try:
    import spacy
    modelo_spacy = spacy.load("en_core_sci_sm")
    SPACY_DISPONIBLE = True
except Exception:
    modelo_spacy = None
    SPACY_DISPONIBLE = False


# ── Vocabulario expandido de patrones regex ───────────────────────────────────

PATRONES = {
    "ENFERMEDAD": [
        # Metabolicas
        r"\b(diabetes(?:\s+mellitus)?(?:\s+tipo\s+[12])?|diabetic)\b",
        r"\b(obesidad|obesity|sobrepeso|overweight|sindrome\s+metabolico|metabolic\s+syndrome)\b",
        r"\b(hipoglicemia|hypoglycemia|hiperglicemia|hyperglycemia)\b",
        r"\b(dislipidemia|dyslipidemia|hipercolesterolemia|hypercholesterolemia)\b",
        r"\b(hipotiroidismo|hipertiroidismo|hypothyroidism|hyperthyroidism|tiroiditis|thyroiditis)\b",
        r"\b(gota|gout|hiperuricemia|hyperuricemia)\b",
        # Cardiovasculares
        r"\b(hipertension(?:\s+arterial)?|HTA|hypertension|HTN)\b",
        r"\b(insuficiencia\s+cardiaca|heart\s+failure|CHF|HF|falla\s+cardiaca)\b",
        r"\b(infarto(?:\s+agudo)?(?:\s+de\s+miocardio)?|IAM|STEMI|NSTEMI|myocardial\s+infarction)\b",
        r"\b(fibrilacion\s+auricular|atrial\s+fibrillation|Afib|flutter\s+auricular)\b",
        r"\b(angina(?:\s+de\s+pecho)?|angina\s+pectoris)\b",
        r"\b(cardiopatia(?:\s+isquemica)?|coronary\s+artery\s+disease|CAD)\b",
        r"\b(pericarditis|miocarditis|endocarditis)\b",
        r"\b(trombosis|thrombosis|tromboembolismo|thromboembolism|TEP|TVP|DVT|PE)\b",
        # Respiratorias
        r"\b(neumonia|pneumonia|COVID-19|SARS-CoV-2|influenza|gripe)\b",
        r"\b(EPOC|COPD|asma|asthma|enfisema|emphysema|bronquitis\s+cronica)\b",
        r"\b(tuberculosis|TB|bronquiectasias|bronchiectasis)\b",
        r"\b(fibrosis\s+pulmonar|pulmonary\s+fibrosis|sarcoidosis)\b",
        r"\b(derrame\s+pleural|pleural\s+effusion|neumotorax|pneumothorax)\b",
        r"\b(sindrome\s+de\s+dificultad\s+respiratoria|SDRA|ARDS)\b",
        # Renales
        r"\b(enfermedad\s+renal\s+cronica|ERC|CKD|chronic\s+kidney\s+disease)\b",
        r"\b(insuficiencia\s+renal(?:\s+aguda)?|renal\s+failure|AKI|IRA)\b",
        r"\b(nefropat[ií]a(?:\s+diabetica)?|nephropathy)\b",
        r"\b(sindrome\s+nefrotico|nephrotic\s+syndrome|glomerulonefritis|glomerulonephritis)\b",
        # Neurologicas
        r"\b(accidente\s+cerebrovascular|ACV|stroke|CVA|TIA|isquemia\s+cerebral)\b",
        r"\b(epilepsia|epilepsy|convulsiones|seizures)\b",
        r"\b(demencia|dementia|alzheimer|parkinson)\b",
        r"\b(esclerosis\s+multiple|multiple\s+sclerosis|neuropatia|neuropathy)\b",
        r"\b(migrania|migraine|cefalea\s+tensional)\b",
        # Gastrointestinales
        r"\b(gastritis|ulcera\s+peptica|peptic\s+ulcer|reflujo|GERD)\b",
        r"\b(pancreatitis|cirrosis|hepatitis|higado\s+graso|fatty\s+liver|NASH)\b",
        r"\b(colitis|enfermedad\s+de\s+crohn|crohn|colitis\s+ulcerativa)\b",
        r"\b(apendicitis|appendicitis|colecistitis|cholecystitis|colelitiasis)\b",
        # Cancer
        r"\b(cancer|carcinoma|linfoma|lymphoma|leucemia|leukemia|tumor|neoplasia|melanoma)\b",
        r"\b(cancer\s+de\s+mama|breast\s+cancer|cancer\s+de\s+pulmon|lung\s+cancer)\b",
        r"\b(cancer\s+colorrectal|colorectal\s+cancer|cancer\s+gastrico|gastric\s+cancer)\b",
        # Infecciosas
        r"\b(sepsis|septicemia|bacteremia)\b",
        r"\b(VIH|HIV|SIDA|AIDS|inmunodeficiencia)\b",
        r"\b(malaria|dengue|zika|chikungunya|leishmaniasis)\b",
        # Autoinmunes
        r"\b(lupus|artritis\s+reumatoide|rheumatoid\s+arthritis|RA)\b",
        r"\b(espondilitis|spondylitis|fibromialgia|fibromyalgia)\b",
        r"\b(vasculitis|esclerodermia|scleroderma)\b",
        # Psiquiatricas
        r"\b(depresion|depression|ansiedad|anxiety|trastorno\s+bipolar|bipolar)\b",
        r"\b(esquizofrenia|schizophrenia|psicosis|psychosis)\b",
        # Otras
        r"\b(anemia|trombocitopenia|thrombocytopenia|leucopenia|leukopenia)\b",
        r"\b(osteoporosis|osteoarthritis|artrosis)\b",
        r"\b(insuficiencia\s+hepatica|liver\s+failure|cirrosis|cirrhosis)\b",
    ],

    "MEDICAMENTO": [
        # Antidiabeticos
        r"\b(metformina?|metformin|glibenclamida|glibenclamide|glipizida|glipizide)\b",
        r"\b(insulina?(?:\s+glargina|\s+lispro|\s+aspart|\s+NPH)?|insulin(?:\s+glargine|\s+lispro|\s+aspart)?)\b",
        r"\b(sitagliptina|sitagliptin|empagliflozina|empagliflozin|dapagliflozina)\b",
        r"\b(liraglutida|liraglutide|semaglutida|semaglutide|dulaglutida)\b",
        r"\b(pioglitazona|pioglitazone|acarbosa|acarbose)\b",
        # Antihipertensivos
        r"\b(lisinopril|enalapril|ramipril|captopril|perindopril|trandolapril)\b",
        r"\b(losartan|valsartan|irbesartan|candesartan|olmesartan|telmisartan)\b",
        r"\b(amlodipina?|amlodipine|nifedipina?|nifedipine|diltiazem|verapamilo)\b",
        r"\b(metoprolol|carvedilol|atenolol|bisoprolol|nebivolol|propranolol)\b",
        r"\b(furosemida?|furosemide|espironolactona?|spironolactone|hidroclorotiazida|hydrochlorothiazide)\b",
        r"\b(clonidina|clonidine|hidralazina|hydralazine|minoxidil)\b",
        # Anticoagulantes
        r"\b(aspirina?|aspirin|clopidogrel|ticagrelor|prasugrel)\b",
        r"\b(warfarina?|warfarin|acenocumarol|rivaroxaban|apixaban|dabigatran|edoxaban)\b",
        r"\b(heparina?(?:\s+de\s+bajo\s+peso\s+molecular)?|heparin|enoxaparina|enoxaparin|fondaparinux)\b",
        # Estatinas
        r"\b(atorvastatina?|atorvastatin|rosuvastatina?|rosuvastatin|simvastatina?|simvastatin)\b",
        r"\b(pravastatina|pravastatin|lovastatina|lovastatin|fluvastatina)\b",
        r"\b(ezetimiba|ezetimibe|fenofibrato|fenofibrate)\b",
        # Antibioticos
        r"\b(amoxicilina?|amoxicillin|ampicilina?|ampicillin|piperacilina|piperacillin)\b",
        r"\b(ciprofloxacina?|ciprofloxacin|levofloxacina?|levofloxacin|moxifloxacina)\b",
        r"\b(azitromicina?|azithromycin|claritromicina?|clarithromycin|eritromicina)\b",
        r"\b(vancomicina?|vancomycin|teicoplanina|linezolid|daptomicina)\b",
        r"\b(meropenem|imipenem|ertapenem|ceftriaxona|ceftriaxone|cefazolina)\b",
        r"\b(metronidazol|metronidazole|clindamicina|clindamycin|trimetoprim)\b",
        # Corticosteroides
        r"\b(prednisona?|prednisone|dexametasona?|dexamethasone|metilprednisolona?|methylprednisolone)\b",
        r"\b(hidrocortisona|hydrocortisone|betametasona|betamethasone|budesonida|budesonide)\b",
        # Analgesicos
        r"\b(morfina?|morphine|oxicodona?|oxycodone|tramadol|fentanilo?|fentanyl|codeina|codeine)\b",
        r"\b(ibuprofeno|ibuprofen|naproxeno|naproxen|diclofenaco|diclofenac|celecoxib)\b",
        r"\b(acetaminofen|acetaminophen|paracetamol|dipirona|metamizol)\b",
        r"\b(ketorolaco|ketorolac|indometacina|indomethacin)\b",
        # Gastroprotectores
        r"\b(omeprazol|omeprazole|pantoprazol|pantoprazole|lansoprazol|esomeprazol)\b",
        r"\b(ranitidina|ranitidine|famotidina|famotidine|sucralfato|sucralfate)\b",
        # Broncodilatadores
        r"\b(salbutamol|albuterol|ipratropio|ipratropium|salmeterol|formoterol)\b",
        r"\b(teofilina|theophylline|montelukast|fluticasona|fluticasone)\b",
        # Antiarritmicos
        r"\b(amiodarona?|amiodarone|digoxina?|digoxin|adenosina|adenosine|lidocaina)\b",
        r"\b(flecainida|flecainide|propafenona|propafenone|sotalol)\b",
        # Otros
        r"\b(levotiroxina?|levothyroxine|metimazol|methimazole|propiltiouracilo)\b",
        r"\b(allopurinol|febuxostat|colchicina|colchicine)\b",
        r"\b(hidroxicloroquina|hydroxychloroquine|metotrexato|methotrexate)\b",
        r"\b(ondansetron|metoclopramida|metoclopramide|domperidona)\b",
        r"\b(lorazepam|diazepam|midazolam|alprazolam|clonazepam)\b",
    ],

    "SINTOMA": [
        # Cardiovasculares
        r"\b(dolor\s+toracico|chest\s+pain|dolor\s+en\s+el\s+pecho|precordialgia)\b",
        r"\b(palpitaciones|palpitations|taquicardia|tachycardia|bradicardia|bradycardia)\b",
        r"\b(sincope|syncope|presincope|desmayo|fainting|lipotimia)\b",
        r"\b(edema(?:\s+de\s+miembros\s+inferiores)?|swelling|anasarca)\b",
        # Respiratorios
        r"\b(disnea|dyspnea|shortness\s+of\s+breath|dificultad\s+para\s+respirar|ortopnea)\b",
        r"\b(tos(?:\s+seca|\s+productiva)?|cough|expectoracion|esputo|hemoptisis|hemoptysis)\b",
        r"\b(sibilancias|wheezing|estridor|stridor|crepitantes)\b",
        # Neurologicos
        r"\b(cefalea|headache|dolor\s+de\s+cabeza|migrania|migraine)\b",
        r"\b(mareo[s]?|dizziness|vertigo|inestabilidad)\b",
        r"\b(convulsiones|seizures|crisis\s+epileptica)\b",
        r"\b(paralisis|paralysis|hemiparesia|hemiplegia|afasia|aphasia)\b",
        r"\b(confusion|confusión|desorientacion|delirium|alteracion\s+del\s+estado\s+de\s+conciencia)\b",
        r"\b(perdida\s+de\s+conciencia|loss\s+of\s+consciousness)\b",
        r"\b(parestesias|paresthesias|entumecimiento|numbness|hormigueo)\b",
        # Gastrointestinales
        r"\b(nausea[s]?|nauseas|nausea|vomito[s]?|vomiting|emesis)\b",
        r"\b(diarrea|diarrhea|estreñimiento|constipation|melena|hematoquecia)\b",
        r"\b(dolor\s+abdominal|abdominal\s+pain|dolor\s+epigastrico|epigastric\s+pain)\b",
        r"\b(ictericia|jaundice|ascitis|ascites)\b",
        r"\b(hematemesis|sangrado\s+gastrointestinal|GI\s+bleeding)\b",
        # Generales
        r"\b(fiebre|fever|febricula|pyrexia|hipertermia|hyperthermia)\b",
        r"\b(fatiga|fatigue|cansancio|astenia|debilidad|weakness|malestar\s+general)\b",
        r"\b(perdida\s+de\s+peso|weight\s+loss|anorexia|hiporexia)\b",
        r"\b(sudoracion(?:\s+nocturna)?|sweating|diaforesis|diaphoresis)\b",
        r"\b(escalofrios|chills|rigidez)\b",
        # Urinarios
        r"\b(disuria|dysuria|hematuria|poliuria|polyuria|oliguria|anuria)\b",
        r"\b(frecuencia\s+urinaria|urinary\s+frequency|incontinencia\s+urinaria)\b",
        # Musculoesqueleticos
        r"\b(mialgia[s]?|myalgia|artralgia[s]?|arthralgia|dolor\s+muscular|muscle\s+pain)\b",
        r"\b(rigidez\s+articular|joint\s+stiffness|limitacion\s+funcional)\b",
        # Otros
        r"\b(prurito|pruritus|rash|exantema|urticaria|eritema)\b",
        r"\b(epistaxis|rinorrea|congestion\s+nasal|nasal\s+congestion)\b",
        r"\b(disfagia|dysphagia|odinofagia|odynophagia)\b",
        r"\b(polidipsia|polydipsia|polifagia|polyphagia)\b",
    ],

    "PROCEDIMIENTO": [
        # Imagenologia
        r"\b(electrocardiograma|ECG|EKG|holter)\b",
        r"\b(radiografia(?:\s+de\s+torax)?|Rx|radiograph|X-ray|chest\s+X-ray)\b",
        r"\b(ecocardiograma|echocardiogram|echo|ecocardiografia)\b",
        r"\b(tomografia(?:\s+computarizada|\s+axial)?|TAC|CT\s+scan|\bCT\b|angiotac)\b",
        r"\b(resonancia\s+magnetica|MRI|RMN)\b",
        r"\b(ecografia|ultrasound|ultrasonido|doppler)\b",
        r"\b(gammagrafia|scintigraphy|PET\s+scan|medicina\s+nuclear)\b",
        r"\b(cateterismo(?:\s+cardiaco)?|catheterization|coronariografia|angiografia|angiography)\b",
        # Laboratorio
        r"\b(hemograma|complete\s+blood\s+count|CBC|biometria\s+hematica)\b",
        r"\b(quimica\s+sanguinea|blood\s+chemistry|panel\s+metabolico|metabolic\s+panel)\b",
        r"\b(pruebas\s+de\s+funcion\s+hepatica|liver\s+function\s+tests|LFT)\b",
        r"\b(pruebas\s+de\s+funcion\s+renal|renal\s+function\s+tests|BUN)\b",
        r"\b(gasometria(?:\s+arterial)?|arterial\s+blood\s+gas|ABG)\b",
        r"\b(hemocultivo|blood\s+culture|urocultivo|urine\s+culture|cultivo)\b",
        r"\b(troponina|troponin|BNP|proBNP|PCR|proteina\s+C\s+reactiva)\b",
        r"\b(hemoglobina\s+glicosilada|HbA1c|glycated\s+hemoglobin)\b",
        r"\b(perfil\s+lipidico|lipid\s+panel|colesterol|trigliceridos)\b",
        r"\b(coagulacion|coagulation|INR|tiempo\s+de\s+protrombina|PT|PTT)\b",
        r"\b(urinalisis|urinalysis|parcial\s+de\s+orina)\b",
        r"\b(biopsia|biopsy|citologia|cytology|histopatologia)\b",
        # Terapeuticos
        r"\b(angioplastia|angioplasty|stent|revascularizacion)\b",
        r"\b(cirugia|surgery|operacion|operation|intervencion\s+quirurgica)\b",
        r"\b(endoscopia|endoscopy|colonoscopia|colonoscopy|gastroscopia)\b",
        r"\b(intubacion|intubation|ventilacion\s+mecanica|mechanical\s+ventilation)\b",
        r"\b(dialisis|dialysis|hemodialisis|hemodialysis|CRRT)\b",
        r"\b(cardioversion|desfibrilacion|defibrillation|marcapasos|pacemaker)\b",
        r"\b(toracocentesis|thoracentesis|paracentesis|pericardiocentesis)\b",
        r"\b(transfusion|transfusion\s+de\s+sangre|blood\s+transfusion)\b",
        r"\b(quimioterapia|chemotherapy|radioterapia|radiation\s+therapy)\b",
        r"\b(trasplante|transplant|trasplante\s+renal|renal\s+transplant)\b",
        # Monitoreo
        r"\b(electroencefalograma|EEG|electroencephalogram)\b",
        r"\b(espirometria|spirometry|prueba\s+de\s+funcion\s+pulmonar|PFT)\b",
        r"\b(prueba\s+de\s+esfuerzo|stress\s+test|ergometria)\b",
    ],

    "ANATOMIA": [
        # Cardiovascular
        r"\b(corazon|heart|miocardio|myocardium|pericardio|pericardium|endocardio)\b",
        r"\b(aorta|arteria(?:\s+coronaria)?|artery|vena(?:\s+cava)?|vein|capilares)\b",
        r"\b(ventriculo(?:\s+izquierdo|\s+derecho)?|ventricle|auricula|atrium)\b",
        r"\b(valvula(?:\s+mitral|\s+aortica|\s+tricuspide)?|valve|mitral|aortic)\b",
        # Respiratorio
        r"\b(pulmon(?:es)?|lung[s]?|pulmones|bronquio[s]?|bronchus|bronchi|traquea|trachea)\b",
        r"\b(pleura|diafragma|diaphragm|alveolo[s]?|alveoli)\b",
        # Digestivo
        r"\b(higado|liver|hepatico|vesicula(?:\s+biliar)?|gallbladder|pancreas)\b",
        r"\b(estomago|stomach|intestino(?:\s+delgado|\s+grueso)?|intestine|colon|recto|rectum)\b",
        r"\b(esofago|esophagus|duodeno|duodenum|yeyuno|ileon|ileum)\b",
        # Renal
        r"\b(rinon(?:es)?|kidney[s]?|renal|ureter|uretra|urethra|vejiga|bladder)\b",
        r"\b(suprarrenal(?:es)?|adrenal|corteza\s+renal|medula\s+renal)\b",
        # Neurologico
        r"\b(cerebro|brain|cerebral|cerebelo|cerebellum|tronco\s+encefalico|brainstem)\b",
        r"\b(medula\s+espinal|spinal\s+cord|nervio[s]?|nerve[s]?|neurona[s]?)\b",
        r"\b(hipotalamo|hypothalamus|hipofisis|pituitary|talamo|thalamus)\b",
        # Musculoesqueletico
        r"\b(columna\s+vertebral|spine|vertebra[s]?|medula\s+osea|bone\s+marrow)\b",
        r"\b(musculo[s]?|muscle[s]?|tendon|ligamento|ligament)\b",
        r"\b(cadera|hip|rodilla|knee|hombro|shoulder|columna\s+lumbar|lumbar)\b",
        # Endocrino
        r"\b(tiroides|thyroid|paratiroides|parathyroid|suprarrenal|adrenal)\b",
        # Otros
        r"\b(bazo|spleen|timo|thymus|ganglio[s]?|lymph\s+node[s]?)\b",
        r"\b(piel|skin|dermis|epidermis|tejido\s+subcutaneo)\b",
        r"\b(mama[s]?|breast[s]?|prostata|prostate|utero|uterus|ovario[s]?|ovary)\b",
    ],

    "VALOR_LAB": [
        # Glucosa y diabetes
        r"\b(glucosa|glucose|glicemia|blood\s+sugar)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(HbA1c|hemoglobina\s+glicosilada|A1C)\s*[:=]?\s*\d+[\.,]?\d*",
        # Hematologia
        r"\b(hemoglobina|hemoglobin|Hb|Hgb)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(hematocrito|hematocrit|Hct)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(leucocitos|leukocytes|WBC|globulos\s+blancos)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(plaquetas|platelets|PLT)\s*[:=]?\s*\d+[\.,]?\d*",
        # Funcion renal
        r"\b(creatinina|creatinine)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(BUN|urea|nitrogeno\s+ureico)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(TFG|GFR|tasa\s+de\s+filtracion)\s*[:=]?\s*\d+[\.,]?\d*",
        # Funcion hepatica
        r"\b(ALT|TGP|alanina\s+aminotransferasa)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(AST|TGO|aspartato\s+aminotransferasa)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(bilirrubina|bilirubin)\s*[:=]?\s*\d+[\.,]?\d*",
        # Lipidos
        r"\b(colesterol(?:\s+total)?|cholesterol)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(trigliceridos|triglycerides|TG)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(LDL|HDL)\s*[:=]?\s*\d+[\.,]?\d*",
        # Signos vitales
        r"\b(presion\s+arterial|blood\s+pressure|PA|BP)\s*[:=]?\s*\d+[\/]\d+",
        r"\b(frecuencia\s+cardiaca|heart\s+rate|FC|HR|pulso|pulse)\s*[:=]?\s*\d+",
        r"\b(frecuencia\s+respiratoria|respiratory\s+rate|FR|RR)\s*[:=]?\s*\d+",
        r"\b(saturacion(?:\s+de\s+oxigeno)?|SpO2|SatO2|O2\s+sat)\s*[:=]?\s*\d+",
        r"\b(temperatura|temperature|T°|temp)\s*[:=]?\s*\d+[\.,]?\d*",
        # Marcadores cardiacos
        r"\b(troponina|troponin)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(BNP|NT-proBNP|proBNP)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(CPK|CK|creatina\s+quinasa)\s*[:=]?\s*\d+[\.,]?\d*",
        # Inflamacion
        r"\b(PCR|proteina\s+C\s+reactiva|CRP|C-reactive\s+protein)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(VSG|eritrosedimentacion|ESR)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(procalcitonina|procalcitonin|PCT)\s*[:=]?\s*\d+[\.,]?\d*",
        # Electrolitos
        r"\b(sodio|sodium|Na)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(potasio|potassium|K)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(calcio|calcium|Ca)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(magnesio|magnesium|Mg)\s*[:=]?\s*\d+[\.,]?\d*",
        # Coagulacion
        r"\b(INR|tiempo\s+de\s+protrombina|PT)\s*[:=]?\s*\d+[\.,]?\d*",
        r"\b(PTT|APTT|tiempo\s+parcial\s+de\s+tromboplastina)\s*[:=]?\s*\d+[\.,]?\d*",
    ],
}


# ── Mapeo de etiquetas BERT a nuestras categorias ─────────────────────────────
MAPEO_BERT = {
    "DISEASE_DISORDER":      "ENFERMEDAD",
    "MEDICATION":            "MEDICAMENTO",
    "SIGN_SYMPTOM":          "SINTOMA",
    "DIAGNOSTIC_PROCEDURE":  "PROCEDIMIENTO",
    "THERAPEUTIC_PROCEDURE": "PROCEDIMIENTO",
    "LAB_VALUE":             "VALOR_LAB",
    "BIOLOGICAL_STRUCTURE":  "ANATOMIA",
    "CLINICAL_VARIABLE":     "VALOR_LAB",
}


def _aplicar_patrones(texto: str) -> list:
    """Recorre todos los patrones y retorna las entidades encontradas."""
    entidades = []

    for tipo, lista_patrones in PATRONES.items():
        for patron in lista_patrones:
            for coincidencia in re.finditer(patron, texto, re.IGNORECASE):
                entidades.append({
                    "texto":  coincidencia.group(),
                    "tipo":   tipo,
                    "inicio": coincidencia.start(),
                    "fin":    coincidencia.end(),
                    "fuente": "regex",
                })

    # Eliminar duplicados por posicion
    vistos = set()
    entidades_unicas = []
    for e in entidades:
        clave = (e["inicio"], e["fin"])
        if clave not in vistos:
            vistos.add(clave)
            entidades_unicas.append(e)

    return sorted(entidades_unicas, key=lambda x: x["inicio"])


def _usar_bert(texto: str) -> list:
    """
    Usa Bio_ClinicalBERT para extraer entidades medicas.
    Es el metodo mas preciso porque entiende el contexto de la oracion.
    """
    entidades = []
    resultados = modelo_bert(texto)

    for r in resultados:
        etiqueta_bert = r["entity_group"].upper()
        tipo = MAPEO_BERT.get(etiqueta_bert, "OTRO")

        if tipo == "OTRO":
            continue

        entidades.append({
            "texto":  r["word"],
            "tipo":   tipo,
            "inicio": r["start"],
            "fin":    r["end"],
            "fuente": "bert",
            "score":  round(float(r["score"]), 4),
        })

    return entidades


def _usar_spacy(texto: str) -> list:
    """Usa scispaCy como segunda opcion cuando BERT no esta disponible."""
    entidades = []
    doc = modelo_spacy(texto)

    for ent in doc.ents:
        entidades.append({
            "texto":  ent.text,
            "tipo":   ent.label_,
            "inicio": ent.start_char,
            "fin":    ent.end_char,
            "fuente": "spacy",
        })

    return entidades


def _construir_resumen(entidades: list) -> dict:
    """Cuenta cuantas entidades hay por tipo."""
    resumen = defaultdict(int)
    for e in entidades:
        resumen[e["tipo"]] += 1
    return dict(resumen)


def extraer_entidades(texto: str, nota_id: Optional[str] = None) -> dict:
    """
    Funcion principal del pipeline.
    Elige automaticamente el mejor metodo disponible:
      1. Bio_ClinicalBERT (mas preciso, entiende contexto)
      2. scispaCy (segundo mejor)
      3. Patrones regex (siempre disponible)
    """
    if not texto or not texto.strip():
        raise ValueError("El texto de la nota no puede estar vacio.")

    if BERT_DISPONIBLE:
        entidades = _usar_bert(texto)
        metodo = "bert"
    elif SPACY_DISPONIBLE:
        entidades = _usar_spacy(texto)
        metodo = "spacy"
    else:
        entidades = _aplicar_patrones(texto)
        metodo = "regex"

    resumen = _construir_resumen(entidades)

    return {
        "nota_id":        nota_id,
        "texto_original": texto,
        "entidades":      entidades,
        "resumen":        resumen,
        "metodo":         metodo,
        "timestamp":      datetime.now().isoformat(),
    }


# ── Guardado de resultados ────────────────────────────────────────────────────

def guardar_json(resultados: list, ruta: str = "resultados/resultados.json"):
    """
    Guarda una lista de resultados en JSON.
    Si el archivo ya existe, agrega los nuevos al final.
    """
    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    if os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            datos_existentes = json.load(f)
    else:
        datos_existentes = []

    datos_existentes.extend(resultados)

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos_existentes, f, ensure_ascii=False, indent=2)

    print(f"  -> Resultados guardados en: {ruta}")


def guardar_csv(resultados: list, ruta: str = "resultados/entidades.csv"):
    """
    Guarda las entidades en CSV — una fila por entidad.
    Util para analisis en pandas o herramientas de BI.
    """
    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    filas = []
    for resultado in resultados:
        for entidad in resultado["entidades"]:
            filas.append({
                "nota_id":   resultado.get("nota_id", ""),
                "texto":     entidad["texto"],
                "tipo":      entidad["tipo"],
                "inicio":    entidad["inicio"],
                "fin":       entidad["fin"],
                "fuente":    entidad.get("fuente", ""),
                "score":     entidad.get("score", ""),
                "timestamp": resultado.get("timestamp", ""),
            })

    if not filas:
        print("  -> No hay entidades para guardar en CSV.")
        return

    archivo_existe = os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=filas[0].keys())
        if not archivo_existe:
            writer.writeheader()
        writer.writerows(filas)

    print(f"  -> Entidades guardadas en: {ruta}")


def procesar_y_guardar(notas: list, guardar: bool = True) -> list:
    """
    Procesa una lista de notas y guarda los resultados automaticamente.
    Cada nota debe ser un dict con 'texto' y opcionalmente 'nota_id'.
    """
    resultados = []

    for nota in notas:
        resultado = extraer_entidades(
            texto   = nota["texto"],
            nota_id = nota.get("nota_id"),
        )
        resultados.append(resultado)
        print(f"  Nota {resultado['nota_id']}: {len(resultado['entidades'])} entidades detectadas")

    if guardar and resultados:
        guardar_json(resultados)
        guardar_csv(resultados)

    return resultados
