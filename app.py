from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image
import os
import time
import torch
import base64
from io import BytesIO
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

try:
    from airllm import AutoModel
    AIRLLM_AVAILABLE = True
    print("✅ AirLLM package found!")
except ImportError:
    AIRLLM_AVAILABLE = False
    print("⚠️ AirLLM not installed. Install with: pip install airllm")

try:
    from transformers import CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

vision_model = None
vision_processor = None
llm_model = None
AIRLLM_READY = False

# ── Expanded label list ────────────────────────────────────────────────────────
PLANT_DISEASE_LABELS = [
    # ── Healthy ──────────────────────────────────────────────────────────────
    "healthy green plant leaf",
    "healthy plant fruit",
    "healthy plant stem and branches",
    "healthy vibrant green plant",
    "healthy seedling plant",

    # ── Leaf diseases ─────────────────────────────────────────────────────────
    "plant leaf with powdery mildew white coating",
    "plant leaf with downy mildew gray fuzz",
    "plant leaf with leaf blight brown dead spots",
    "plant leaf with rust disease orange pustules",
    "plant leaf with anthracnose dark sunken lesions",
    "plant leaf with leaf spot disease circular spots",
    "plant leaf with black spot disease roses",
    "plant leaf with cercospora leaf spot gray center",
    "plant leaf with septoria leaf spot small spots",
    "plant leaf with bacterial leaf spot water soaked",
    "plant leaf with bacterial blight dark lesions",
    "plant leaf with angular leaf spot bacterial",
    "plant leaf with viral mosaic mottled pattern",
    "plant leaf with yellow mosaic virus",
    "plant leaf with curl virus distorted leaves",
    "plant leaf with nutrient deficiency yellowing chlorosis",
    "plant leaf with iron deficiency interveinal chlorosis",
    "plant leaf with magnesium deficiency yellow between veins",
    "plant leaf with nitrogen deficiency pale yellow leaves",
    "plant leaf with canker disease sunken stem lesion",
    "plant leaf with root rot wilting collapse",
    "plant leaf with sooty mold black coating",
    "plant leaf with fire blight scorched appearance",
    "plant leaf with gray mold botrytis fuzzy growth",
    "plant leaf with late blight dark water soaked spots",
    "plant leaf with early blight concentric ring spots",
    "plant leaf with damping off seedling collapse",
    "plant leaf with verticillium wilt yellowing one side",
    "plant leaf with fusarium wilt brown stem inside",
    "plant leaf with crown rot base of plant rotting",

    # ── Fruit diseases ────────────────────────────────────────────────────────
    "fruit with black rot disease dark shriveled",
    "fruit with brown rot mold spreading",
    "fruit with anthracnose spots sunken dark lesions on fruit",
    "fruit with bacterial canker lesions raised spots",
    "fruit with scab disease rough corky patches",
    "fruit with blossom end rot dark bottom",
    "fruit with botrytis gray mold fuzzy",
    "fruit with powdery mildew white coating on fruit",
    "rotten fruit with fungal decay soft mushy",
    "fruit with sunscald bleached white patches",
    "fruit with fire blight diseased fruit mummified",
    "fruit with bitter rot circular lesions",
    "fruit with sooty blotch dark smudges on skin",
    "fruit with flyspeck tiny black dots on skin",
    "fruit with alternaria rot black mold",
    "fruit with fusarium rot pink mold on fruit",
    "fruit with phytophthora rot water soaked fruit",
    "fruit cracked split skin",
    "fruit with russeting rough skin texture",

    # ── Insects on leaves ─────────────────────────────────────────────────────
    "aphids cluster small green insects on plant leaf",
    "black aphids colony on plant stem",
    "woolly aphids white fluffy coating on stem",
    "spider mites tiny red dots webbing on leaf underside",
    "two spotted spider mite stippling damage",
    "whitefly tiny white insects flying from plant",
    "mealybugs white cottony mass on plant",
    "citrus mealybug on stem junction",
    "soft scale insects brown oval bumps on stem",
    "armored scale insects on bark",
    "thrips silver streak damage on leaf surface",
    "leaf miner serpentine tunnels in leaf",
    "caterpillar green worm chewing leaf edge",
    "armyworm brown striped caterpillar on plant",
    "hornworm large green caterpillar on plant",
    "cutworm on plant base",
    "grasshopper large insect chewing leaf",
    "locust swarm damage on plant",
    "flea beetle tiny holes in leaf",
    "cucumber beetle yellow black striped beetle on plant",
    "colorado potato beetle orange striped on leaf",
    "japanese beetle metallic green brown beetle on plant",
    "ladybug red with black spots on plant leaf",
    "black ladybug with red spots on plant",
    "spotted ladybug beetle on leaf",
    "black stink bug shield shaped on plant",
    "brown marmorated stink bug on fruit",
    "leaf footed bug long legs on plant",
    "squash bug gray flat bug on plant",
    "harlequin bug colorful stink bug on plant",
    "black vine weevil notched leaf margins",
    "boll weevil on cotton plant",
    "fruit fly small fly on damaged fruit",
    "fungus gnat small fly near soil plant",
    "leafhopper small wedge shaped insect on leaf",
    "planthopper on plant stem",
    "psyllid jumping plant lice on leaf",
    "lace bug damage stippled bleached leaves",
    "sawfly larvae slug-like on leaf",
    "tent caterpillar webbing nest on branch",
    "bagworm hanging silk bag on branch",
    "codling moth larvae in fruit",
    "corn earworm in corn fruit",
    "tomato fruitworm larva in fruit",
    "black carpenter ant on plant stem",
    "fire ant on plant",
    "termite damage on plant base",
    "black fly aphid cluster on bean plant",
    "red spider mite fine webbing on underside",
    "broad mite distorted new growth curling",
    "russet mite bronzing on tomato",
    "nematode galls on roots",
    "wireworm damage on root",
]

# ── Keyword maps for category detection ───────────────────────────────────────
INSECT_KEYWORDS = [
    "aphid", "spider mite", "whitefly", "mealybug", "thrips",
    "scale insect", "scale insects", "soft scale", "armored scale",
    "leaf miner", "caterpillar", "armyworm", "hornworm", "cutworm",
    "grasshopper", "locust", "flea beetle", "cucumber beetle",
    "colorado potato beetle", "japanese beetle",
    "ladybug", "black ladybug", "spotted ladybug",
    "stink bug", "leaf footed bug", "squash bug", "harlequin bug",
    "fruit fly", "fungus gnat", "leafhopper", "planthopper",
    "psyllid", "lace bug", "sawfly", "tent caterpillar", "bagworm",
    "codling moth", "corn earworm", "tomato fruitworm",
    "carpenter ant", "fire ant", "termite",
    "black fly", "red spider mite", "broad mite", "russet mite",
    "nematode", "wireworm", "weevil", "beetle", "bug", "insect",
    "larvae", "fly", "ant", "mite", "worm",
]

# Pretty display names mapped from raw label keywords
INSECT_DISPLAY_NAMES = {
    "aphids cluster small green": "Green Aphids",
    "black aphids colony": "Black Aphids",
    "woolly aphids": "Woolly Aphids",
    "spider mites tiny red": "Spider Mites",
    "two spotted spider mite": "Two-Spotted Spider Mite",
    "whitefly tiny white": "Whitefly",
    "mealybugs white cottony": "Mealybugs",
    "citrus mealybug": "Citrus Mealybug",
    "soft scale insects": "Soft Scale Insects",
    "armored scale insects": "Armored Scale Insects",
    "thrips silver streak": "Thrips",
    "leaf miner serpentine": "Leaf Miner",
    "caterpillar green worm": "Caterpillar",
    "armyworm brown striped": "Armyworm",
    "hornworm large green": "Hornworm",
    "cutworm": "Cutworm",
    "grasshopper large": "Grasshopper",
    "locust swarm": "Locust",
    "flea beetle tiny holes": "Flea Beetle",
    "cucumber beetle yellow black": "Cucumber Beetle",
    "colorado potato beetle": "Colorado Potato Beetle",
    "japanese beetle metallic": "Japanese Beetle",
    "ladybug red with black spots": "Ladybug (Beneficial)",
    "black ladybug with red spots": "Black Ladybug (Beneficial)",
    "spotted ladybug beetle": "Spotted Ladybug",
    "black stink bug shield": "Black Stink Bug",
    "brown marmorated stink bug": "Brown Marmorated Stink Bug",
    "leaf footed bug": "Leaf-Footed Bug",
    "squash bug gray flat": "Squash Bug",
    "harlequin bug colorful": "Harlequin Bug",
    "black vine weevil": "Black Vine Weevil",
    "boll weevil": "Boll Weevil",
    "fruit fly small fly": "Fruit Fly",
    "fungus gnat small fly": "Fungus Gnat",
    "leafhopper small wedge": "Leafhopper",
    "planthopper": "Planthopper",
    "psyllid jumping": "Psyllid",
    "lace bug damage": "Lace Bug",
    "sawfly larvae": "Sawfly Larvae",
    "tent caterpillar webbing": "Tent Caterpillar",
    "bagworm hanging": "Bagworm",
    "codling moth larvae": "Codling Moth",
    "corn earworm": "Corn Earworm",
    "tomato fruitworm": "Tomato Fruitworm",
    "black carpenter ant": "Carpenter Ant",
    "fire ant": "Fire Ant",
    "termite damage": "Termite",
    "black fly aphid": "Black Fly (Aphid)",
    "red spider mite fine": "Red Spider Mite",
    "broad mite distorted": "Broad Mite",
    "russet mite bronzing": "Russet Mite",
    "nematode galls": "Root-Knot Nematode",
    "wireworm damage": "Wireworm",
}

BENEFICIAL_INSECTS = ["ladybug", "black ladybug", "spotted ladybug"]


def get_category(label):
    if not label:
        return "unknown"
    label_lower = label.lower()
    if "healthy" in label_lower:
        return "healthy"
    if any(k in label_lower for k in INSECT_KEYWORDS):
        return "insect"
    if "fruit" in label_lower or "rotten" in label_lower:
        return "fruit_disease"
    return "leaf_disease"


def get_display_name(label):
    """Convert raw CLIP label to a clean human-readable name."""
    if not label:
        return "Unknown"
    label_lower = label.lower()
    for key, name in INSECT_DISPLAY_NAMES.items():
        if key in label_lower:
            return name
    # Generic cleanup
    name = label
    for prefix in ["plant leaf with ", "plant with ", "fruit with ",
                    "rotten fruit with ", "healthy green plant ", "healthy plant ",
                    "healthy vibrant green ", "healthy "]:
        name = name.replace(prefix, "")
    for suffix in [" on plant leaf", " on leaf underside", " on plant",
                   " on stem", " on leaf", " on fruit", " in fruit",
                   " on plant fruit", " on bark", " on branch",
                   " cluster", " tunnels", " feeding damage",
                   " larvae damage", " webbing", " on root"]:
        name = name.replace(suffix, "")
    return name.strip().title()


def is_beneficial(label):
    if not label:
        return False
    return any(b in label.lower() for b in BENEFICIAL_INSECTS)


def load_airllm_models():
    global llm_model, AIRLLM_READY
    if not AIRLLM_AVAILABLE:
        return False
    try:
        print("🚀 Loading AirLLM optimized LLM...")
        llm_model = AutoModel.from_pretrained(
            "Qwen/Qwen-7B-Chat", compression="4bit", low_memory=True, device_map="auto")
        print("✅ AirLLM model loaded with 4-bit compression!")
        AIRLLM_READY = True
        return True
    except Exception as e:
        print(f"⚠️ AirLLM loading error: {e}")
        try:
            llm_model = AutoModel.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0", compression="4bit", low_memory=True)
            AIRLLM_READY = True
            return True
        except Exception as e2:
            print(f"❌ AirLLM failed: {e2}")
            return False


def load_clip_vision():
    global vision_model, vision_processor
    if not CLIP_AVAILABLE:
        return False
    try:
        print("📦 Loading CLIP vision model...")
        vision_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        vision_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        print("✅ CLIP model ready!")
        return True
    except Exception as e:
        print(f"⚠️ CLIP error: {e}")
        return False


def analyze_plant_with_clip(image):
    if not (vision_model and vision_processor):
        return None, 0.0
    try:
        inputs = vision_processor(
            text=PLANT_DISEASE_LABELS, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = vision_model(**inputs)
            probs = outputs.logits_per_image[0].softmax(dim=0)
        top_idx = probs.argmax().item()
        return PLANT_DISEASE_LABELS[top_idx], probs[top_idx].item()
    except Exception as e:
        print(f"CLIP analysis error: {e}")
        return None, 0.0


def build_llm_prompt(condition_desc, category, width, height):
    if category == "insect":
        role = "expert entomologist and plant pest specialist"
        task = (
            "Identify the insect or pest and provide a detailed assessment:\n"
            "1. Pest / insect identification\n"
            "2. Confidence level (High/Medium/Low)\n"
            "3. Damage symptoms observed\n"
            "4. Life cycle relevance\n"
            "5. Treatment & control methods (organic & chemical)\n"
            "6. Biological control options\n"
            "7. Urgency level (Immediate/Soon/Monitoring)"
        )
    elif category == "fruit_disease":
        role = "expert plant pathologist specializing in fruit crop diseases"
        task = (
            "Analyze the fruit condition and provide a detailed assessment:\n"
            "1. Disease / disorder identification\n"
            "2. Confidence level (High/Medium/Low)\n"
            "3. Symptoms observed on the fruit\n"
            "4. Causal agent (fungal/bacterial/physiological/insect)\n"
            "5. Post-harvest impact\n"
            "6. Treatment & management\n"
            "7. Urgency level (Immediate/Soon/Monitoring)"
        )
    else:
        role = "expert plant pathologist and agronomist"
        task = (
            "Provide a detailed plant health assessment:\n"
            "1. Likely diagnosis / disease name\n"
            "2. Confidence level (High/Medium/Low)\n"
            "3. Symptoms observed\n"
            "4. Cause (pathogen/environmental/nutritional)\n"
            "5. Treatment recommendations\n"
            "6. Prevention tips\n"
            "7. Urgency level (Immediate/Soon/Monitoring)"
        )
    return (
        f"You are an {role}. Analyze the following plant image and provide a professional diagnosis.\n\n"
        f"Image Analysis: {condition_desc}\nImage dimensions: {width}x{height} pixels\n\n"
        f"{task}\n\nBe specific and actionable:"
    )


def analyze_plant_with_airllm(image_path):
    global vision_model, vision_processor, llm_model, AIRLLM_READY
    try:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        clip_label, clip_confidence = analyze_plant_with_clip(image)
        category = get_category(clip_label)

        if clip_label:
            condition_desc = f"{clip_label} (confidence: {clip_confidence:.1%})"
        else:
            aspect = "portrait" if height > width else "landscape"
            condition_desc = f"A {aspect} image of a plant showing visible characteristics."

        if AIRLLM_READY and llm_model:
            prompt = build_llm_prompt(condition_desc, category, width, height)
            inputs = llm_model.tokenizer(prompt, return_tensors="pt")
            outputs = llm_model.generate(
                inputs.input_ids, max_new_tokens=450, temperature=0.6, do_sample=True)
            diagnosis = llm_model.tokenizer.decode(outputs[0], skip_special_tokens=True)
            is_healthy = category == "healthy"
            health_score = int(clip_confidence * 100) if is_healthy else max(10, int((1 - clip_confidence) * 60))
            return {
                'condition': get_display_name(clip_label),
                'confidence': f"{clip_confidence:.1%}" if clip_label else "N/A",
                'diagnosis': diagnosis,
                'health_score': health_score,
                'is_healthy': is_healthy,
                'category': category,
                'model_used': 'AirLLM + CLIP'
            }
        else:
            return generate_fallback_diagnosis(clip_label, clip_confidence, category, image_path)
    except Exception as e:
        print(f"Analysis error: {e}")
        import traceback; traceback.print_exc()
        return generate_fallback_diagnosis(None, 0.0, "unknown", image_path)


def pil_color_analysis(image_path):
    """Basic PIL color heuristic — runs with zero model downloads."""
    try:
        import numpy as np
        img = Image.open(image_path).convert("RGB")
        pixels = np.array(img).reshape(-1, 3).astype(float)
        r, g, b = pixels[:,0].mean(), pixels[:,1].mean(), pixels[:,2].mean()
        green_dom  = g - max(r, b)
        yellow_score = min(r, g) - b
        brown_score  = r - g - (b * 0.3)
        brightness   = (r + g + b) / 3

        if green_dom > 15:
            return "healthy", "Healthy Plant", 87
        elif brown_score > 20:
            return "leaf_disease", "Possible Leaf Blight / Brown Spot", 40
        elif yellow_score > 20:
            return "leaf_disease", "Possible Yellowing / Nutrient Deficiency", 45
        elif brightness < 60:
            return "leaf_disease", "Possible Dark Spot / Sooty Mold", 42
        else:
            return "healthy", "Plant — No Obvious Issues", 75
    except Exception:
        return "healthy", "Plant Analyzed", 75


def generate_fallback_diagnosis(clip_label, clip_confidence, category, image_path=None):
    # If CLIP gave nothing, fall back to PIL color analysis
    if not clip_label and image_path:
        category, display_name, health_score = pil_color_analysis(image_path)
        clip_confidence = 0.0
    else:
        display_name = get_display_name(clip_label)
        health_score = 88 if category == "healthy" else 45

    is_healthy  = category == "healthy"
    beneficial  = is_beneficial(clip_label)

    # ── Healthy ───────────────────────────────────────────────────────────────
    if is_healthy:
        diagnosis_text = f"""**🌿 PLANT HEALTH ASSESSMENT**

**Status: HEALTHY** ✅
**Identified:** {display_name}

**Observations:**
✓ Foliage color appears normal and vibrant
✓ No visible lesions, spots, or pest presence
✓ Healthy structure and form
✓ Good turgor pressure indicated

**Maintenance Tips:**
• Continue current watering schedule
• Ensure adequate sunlight exposure
• Monitor for early signs of pests or disease weekly
• Apply balanced fertilizer monthly

**Urgency:** 🔵 Routine monitoring"""

    # ── Beneficial insect ─────────────────────────────────────────────────────
    elif beneficial:
        diagnosis_text = f"""**🐞 BENEFICIAL INSECT DETECTED**

**Identified:** {display_name} ✅
**Confidence:** {clip_confidence:.1%}

**Good News:** This is a beneficial insect — it helps control pest populations!

**What It Does:**
• Feeds on aphids, mites, and soft-bodied pest insects
• A single ladybug can eat up to 5,000 aphids in its lifetime
• Acts as a natural biological control agent

**What To Do:**
• Do NOT spray insecticides — you will kill your natural pest control
• Encourage more by planting nectar-rich flowers nearby (dill, fennel, marigold)
• Avoid broad-spectrum pesticides in the garden

**Urgency:** 🔵 No action needed — beneficial presence!"""
        health_score = 90
        is_healthy   = True

    # ── Insect pest ───────────────────────────────────────────────────────────
    elif category == "insect":
        diagnosis_text = f"""**🐛 PEST / INSECT DETECTION**

**Identified:** {display_name} ⚠️
**Confidence:** {clip_confidence:.1%}

**Common Damage Symptoms:**
• Distorted, yellowing, or stippled leaves
• Visible insects, eggs, or webbing on plant surfaces
• Sticky honeydew residue attracting sooty mold
• Premature leaf or fruit drop
• Holes, notches, or chewed leaf margins

**Recommended Control (Organic):**
• Spray neem oil or insecticidal soap solution (weekly)
• Use strong water jets to knock pests off leaves
• Introduce beneficial predators (ladybugs, lacewings, parasitic wasps)
• Apply diatomaceous earth around plant base

**Chemical Options (if severe):**
• Pyrethrin-based insecticides (low residue)
• Spinosad (organic-approved systemic)
• Systemic neonicotinoids (avoid during bloom — harmful to bees)

**Prevention:**
• Inspect new growth and leaf undersides every week
• Avoid over-fertilizing with nitrogen (attracts soft-bodied pests)
• Use yellow or blue sticky traps for early detection
• Quarantine new plants before introducing to garden
• Maintain plant diversity to support natural enemies

**Urgency:** 🔴 Immediate — Act within 48–72 hours to prevent spread"""

    # ── Fruit disease ─────────────────────────────────────────────────────────
    elif category == "fruit_disease":
        diagnosis_text = f"""**🍎 FRUIT DISEASE ASSESSMENT**

**Identified:** {display_name} ⚠️
**Confidence:** {clip_confidence:.1%}

**Observed Symptoms:**
• Discoloration, spots, or lesions on fruit skin
• Sunken or water-soaked areas on surface
• Mold, fungal growth, or sporulation visible
• Premature drop or shriveling

**Recommended Treatment:**
• Remove and destroy ALL visibly infected fruits immediately
• Apply copper-based or systemic fungicide spray
• Improve air circulation by pruning dense canopy
• Avoid wetting fruit during irrigation (use drip irrigation)

**Post-Harvest Handling:**
• Never store infected fruit with healthy produce
• Cool storage (0–4°C) slows fungal spread
• Inspect stored fruit weekly and remove any new infections

**Prevention:**
• Use disease-resistant cultivars where available
• Prune canopy before fruiting season for airflow
• Apply preventive fungicide before and during rainy season
• Remove and bury or burn fallen fruit (do not compost)
• Rotate crops annually

**Urgency:** 🟡 Soon — Address within 1–2 weeks before further spread"""

    # ── Leaf / stem disease ───────────────────────────────────────────────────
    elif category == "leaf_disease":
        diagnosis_text = f"""**🔬 PLANT DISEASE ASSESSMENT**

**Identified:** {display_name} ⚠️
**Confidence:** {clip_confidence:.1%}

**Observed Symptoms:**
• Discoloration, lesions, or spots on plant tissue
• Possible wilting, necrosis, or abnormal growth
• Altered leaf texture, surface coating, or curl
• Yellowing between veins or at leaf margins

**Recommended Treatment:**
• Remove and destroy all visibly affected plant parts immediately
• Apply appropriate fungicide (copper-based, mancozeb, or systemic)
• For bacterial infections use copper bactericide or streptomycin
• Improve air circulation — avoid crowded planting
• Adjust watering: water at the base, not on leaves

**Prevention:**
• Use certified disease-free seeds or transplants
• Practice crop rotation (3-year cycle minimum)
• Maintain proper plant spacing for airflow
• Sanitize tools with 70% alcohol or bleach between plants
• Avoid working with plants when leaves are wet

**Urgency:** 🟡 Soon — Address within 1–2 weeks"""

    # ── Unknown / fallback ────────────────────────────────────────────────────
    else:
        diagnosis_text = f"""**🌱 PLANT HEALTH ASSESSMENT**

**Identified:** {display_name}

**Observations:**
• Plant image analyzed successfully
• No severe disease or pest signs detected
• Continue regular monitoring

**General Plant Care:**
• Ensure proper watering (check soil moisture regularly)
• Verify adequate sunlight for the species
• Inspect leaves and fruit for pests or disease weekly
• Maintain good air circulation around plants

**Urgency:** 🔵 Routine monitoring"""

    return {
        'condition':   display_name,
        'confidence':  f"{clip_confidence:.1%}" if clip_label else "Medium",
        'diagnosis':   diagnosis_text,
        'health_score': health_score,
        'is_healthy':  is_healthy,
        'category':    category,
        'model_used':  'CLIP Vision + Color Analysis'
    }


def get_quick_tips(category, is_healthy, clip_label=None):
    if is_beneficial(clip_label):
        return [
            "🐞 Beneficial insect — do NOT spray",
            "🌸 Plant nectar flowers to attract more",
            "🚫 Avoid broad-spectrum pesticides",
            "🌿 Maintain plant diversity in garden",
        ]
    if is_healthy:
        return [
            "💧 Check soil moisture regularly",
            "☀️ Ensure adequate sunlight",
            "🌿 Inspect for pests every week",
            "🌱 Apply balanced fertilizer monthly",
        ]
    elif category == "insect":
        return [
            "🔍 Check leaf undersides for eggs/larvae",
            "🧴 Spray neem oil or insecticidal soap",
            "🐞 Introduce beneficial predator insects",
            "🪤 Set yellow sticky traps for monitoring",
        ]
    elif category == "fruit_disease":
        return [
            "🍎 Remove infected fruit immediately",
            "💨 Improve air circulation in canopy",
            "💧 Avoid overhead irrigation on fruit",
            "🧪 Apply fungicide before rainy periods",
        ]
    else:
        return [
            "✂️ Remove and destroy infected plant parts",
            "💧 Avoid wetting leaves when watering",
            "🌿 Improve air circulation around plants",
            "🧪 Apply targeted fungicide or bactericide",
        ]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        timestamp = int(time.time())
        filename = secure_filename(f"plant_{timestamp}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        start_time = time.time()
        result = analyze_plant_with_airllm(filepath)
        analysis_time = (time.time() - start_time) * 1000

        score = result['health_score']
        if score >= 80:
            status_emoji, status_text = "🟢", "Healthy"
        elif score >= 50:
            status_emoji, status_text = "🟡", "Needs Attention"
        else:
            status_emoji, status_text = "🔴", "Action Required"

        category_labels = {
            "healthy":       "No Issue Detected",
            "insect":        "Pest / Insect Detected",
            "fruit_disease": "Fruit Disease Detected",
            "leaf_disease":  "Leaf Disease Detected",
            "unknown":       "Condition Unknown",
        }

        return jsonify({
            'success':          True,
            'condition':        result['condition'],
            'confidence':       result['confidence'],
            'diagnosis':        result['diagnosis'],
            'health_score':     score,
            'status_emoji':     status_emoji,
            'status_text':      status_text,
            'is_healthy':       result['is_healthy'],
            'category':         result['category'],
            'category_display': category_labels.get(result['category'], "Detected Condition"),
            'quick_tips':       get_quick_tips(result['category'], result['is_healthy'], result.get('clip_label')),
            'model_used':       result['model_used'],
            'analysis_time_ms': round(analysis_time, 1),
            'image_url':        f"/static/uploads/{filename}"
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🌿 AirLLM PLANT DISEASE & PEST DETECTOR")
    print("="*60)
    print(f"📍 Server:        http://127.0.0.1:5000")
    print(f"📦 AirLLM:        {'Available' if AIRLLM_AVAILABLE else 'Not installed'}")
    print(f"🎯 Detects:       {len(PLANT_DISEASE_LABELS)} plant conditions")
    print(f"🐛 Insects:       Black bugs, ladybugs, beetles, aphids, mites & more")
    print(f"🌿 Diseases:      Blight, rust, mildew, mosaic virus, rot & more")
    print(f"🍎 Fruit issues:  Rot, scab, canker, sunscald & more")
    print("="*60 + "\n")

    import threading
    threading.Thread(target=load_airllm_models, daemon=True).start()
    threading.Thread(target=load_clip_vision,   daemon=True).start()

    app.run(debug=True, host='127.0.0.1', port=5000)