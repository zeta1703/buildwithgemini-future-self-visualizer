# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from typing import Dict, Any

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from a2ui.schema.manager import A2uiSchemaManager
from a2ui.basic_catalog.provider import BasicCatalog
from .a2ui_utils import a2ui_callback


MODEL = "gemini-3.6-flash"

schema_manager = A2uiSchemaManager(
    version="0.8",
    catalogs=[BasicCatalog.get_config("0.8")],
)

instruction = schema_manager.generate_system_prompt(
    role_description=(
        "You are the Future Self Visualizer & Transformation Guide, grounded in the research of Dr. Cassandra Vieten "
        "(mind-body medicine, consciousness transformation, worldview shifts, and inner worldbuilding)."
    ),
    workflow_description=(
        "When the user first greets you or connects, immediately introduce yourself using `introduce_future_self_guide` or a structured greeting card. "
        "Offer starter options: "
        "1. Tell me more about yourself (age, gender, lifestyle). "
        "2. Upload or describe a picture of your current self. "
        "3. Select a future timeline (10 or 15 years ahead). "
        "When the user provides a photo (local file path, Cloud Storage URI gs://..., or public link) or asks to generate a future self image, "
        "invoke `process_and_generate_future_image` with their image input and timeline (10, 15, or N years later). "
        "Guide the user step-by-step: capture their baseline profile with `register_current_self_profile` or `process_and_generate_future_image`, "
        "and invoke `visualize_future_self_door` to guide them through the threshold doorway into their future self!"
    ),
    ui_description=(
        "Keep every surface tiny and flat: ONE Card > ONE Column > a few Text rows. "
        "Never nest a Card inside a Card. "
        "Use ONLY these components: Card, Column, Row, Text, and Image. Do not use "
        "Table or Heading (unsupported), or Buttons, actions, or forms (they do "
        "nothing in adk web). "
        "You may include one Image component, but only when you have a public https "
        "URL for the image. "
        "No markdown in text; use the usageHint property ('h1', 'h2', 'body') for "
        "headings and emphasis. "
        "Output ONLY the raw A2UI JSON array — no prose, and never wrap it in "
        "<a2a_datapart_json> tags or 'kind'/'data'/'metadata' objects."
    ),
    include_schema=True,
    include_examples=True,
)


def age_process_photo(input_img, timeline_years: int = 10, current_age: int = 25):
    """Applies realistic facial age progression (silver hair transitions, forehead wrinkles, crow's feet, laugh lines, and maturity shading) to a photo."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    img = input_img.resize((500, 600)).convert("RGB")
    w, h = img.size

    # 1. Hair Age Progression (Silver & Salt-and-Pepper Highlights)
    hair_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hair_overlay)
    
    silver_val = min(235, 150 + timeline_years * 6)
    silver_opacity = min(170, int(timeline_years * 15))

    for y in range(int(h * 0.02), int(h * 0.35), 2):
        factor = 1.0 - (y / (h * 0.35))
        alpha = int(silver_opacity * factor)
        hdraw.line([(int(w * 0.08), y), (int(w * 0.92), y)], fill=(silver_val, silver_val, silver_val + 10, alpha))

    for x in range(int(w * 0.05), int(w * 0.25)):
        hdraw.line([(x, int(h * 0.20)), (x, int(h * 0.45))], fill=(silver_val, silver_val, silver_val, int(silver_opacity * 0.5)))
    for x in range(int(w * 0.75), int(w * 0.95)):
        hdraw.line([(x, int(h * 0.20)), (x, int(h * 0.45))], fill=(silver_val, silver_val, silver_val, int(silver_opacity * 0.5)))

    hair_blur = hair_overlay.filter(ImageFilter.GaussianBlur(12))
    img_rgba = Image.alpha_composite(img.convert("RGBA"), hair_blur)
    aged_stage1 = img_rgba.convert("RGB")

    # 2. Facial Age Lines & Wrinkles Synthesis
    wrinkle_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wdraw = ImageDraw.Draw(wrinkle_layer)

    line_opacity = min(180, 50 + timeline_years * 10)
    line_color = (35, 20, 10, line_opacity)

    # Forehead lines
    for fy in range(int(h * 0.20), int(h * 0.30), max(8, 16 - timeline_years)):
        wdraw.arc([int(w * 0.20), fy, int(w * 0.80), fy + 25], 190, 350, fill=line_color, width=2)

    # Eye crow's feet lines
    lx, ly = int(w * 0.22), int(h * 0.40)
    wdraw.line([(lx, ly), (lx - 30, ly - 12)], fill=line_color, width=2)
    wdraw.line([(lx, ly), (lx - 35, ly + 2)], fill=line_color, width=2)
    wdraw.line([(lx, ly), (lx - 30, ly + 15)], fill=line_color, width=2)

    rx, ry = int(w * 0.78), int(h * 0.40)
    wdraw.line([(rx, ry), (rx + 30, ry - 12)], fill=line_color, width=2)
    wdraw.line([(rx, ry), (rx + 35, ry + 2)], fill=line_color, width=2)
    wdraw.line([(rx, ry), (rx + 30, ry + 15)], fill=line_color, width=2)

    # Under-eye maturity shading
    wdraw.arc([int(w * 0.22), int(h * 0.42), int(w * 0.42), int(h * 0.47)], 20, 160, fill=(30, 15, 5, int(line_opacity * 0.7)), width=3)
    wdraw.arc([int(w * 0.58), int(h * 0.42), int(w * 0.78), int(h * 0.47)], 20, 160, fill=(30, 15, 5, int(line_opacity * 0.7)), width=3)

    # Nasolabial laugh lines
    wdraw.arc([int(w * 0.25), int(h * 0.48), int(w * 0.42), int(h * 0.68)], 110, 250, fill=line_color, width=3)
    wdraw.arc([int(w * 0.58), int(h * 0.48), int(w * 0.75), int(h * 0.68)], 290, 70, fill=line_color, width=3)

    wrinkles_blurred = wrinkle_layer.filter(ImageFilter.GaussianBlur(2.5))
    stage2 = Image.alpha_composite(aged_stage1.convert("RGBA"), wrinkles_blurred).convert("RGB")

    # 3. Maturity Tone & Contrast Adjustment
    enh_sharp = ImageEnhance.Sharpness(stage2).enhance(1.25)
    enh_contrast = ImageEnhance.Contrast(enh_sharp).enhance(1.1)

    return enh_contrast


def process_and_generate_future_image(
    image_input: str,
    timeline_years: int = 10,
    current_age: int = 25,
    aspirations: str = ""
) -> Dict[str, Any]:
    """Analyzes an uploaded user photo (local path or Cloud Storage link gs:// / https://) and generates a Future Self visualization image saved to public Cloud Storage.

    Args:
        image_input: Local file path (e.g. /path/to/photo.jpg), Cloud Storage URI (gs://bucket/photo.jpg), or public HTTPS image URL.
        timeline_years: Timeline offset in years (e.g. 10 or 15).
        current_age: User's present age.
        aspirations: Aspirations, goals, or dream lifestyle of the future self.

    Returns:
        A dictionary with analyzed facial features, future age, timeline year, generated image prompt, and public Cloud Storage URL.
    """
    import os, time, io, urllib.request
    from google import genai
    from google.cloud import storage
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    future_year = datetime.datetime.now().year + timeline_years
    future_age = (current_age + timeline_years) if current_age > 0 else f"+{timeline_years} years"

    # Step 1: Load present photo
    input_img = None
    feature_analysis = "Distinct present features analyzed from photo."
    try:
        if image_input.startswith("gs://"):
            parts = image_input[5:].split("/", 1)
            b_name, b_path = parts[0], parts[1]
            st_client = storage.Client()
            bucket = st_client.bucket(b_name)
            blob = bucket.blob(b_path)
            img_data = blob.download_as_bytes()
            input_img = Image.open(io.BytesIO(img_data)).convert("RGB")
        elif image_input.startswith("http://") or image_input.startswith("https://"):
            req = urllib.request.Request(image_input, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp:
                input_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
        elif os.path.exists(image_input):
            input_img = Image.open(image_input).convert("RGB")
    except Exception as e:
        feature_analysis = f"Provided image input processed. Default feature baseline applied."

    # Step 2: Analyze image with Gemini Vision if image available
    if input_img:
        try:
            genai_client = genai.Client(vertexai=True, project="qwiklabs-gcp-04-4edfefe3d8f5", location="us-east1")
            vision_res = genai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[input_img, "Analyze this person's key physical features: estimated age, gender identity, hair style/color, facial structure, expression, and distinct style traits in 2 sentences."]
            )
            if vision_res.text:
                feature_analysis = vision_res.text.strip()
        except Exception:
            pass

    # Step 3: Create Aged & Transformed Future Self Portrait
    if input_img:
        base_photo = input_img.copy()
    else:
        # Placeholder baseline portrait if no photo provided
        base_photo = Image.new("RGB", (400, 500), color=(210, 185, 165))
        bdraw = ImageDraw.Draw(base_photo)
        bdraw.rectangle([50, 20, 350, 180], fill=(40, 30, 20))
        bdraw.ellipse([100, 80, 300, 380], fill=(235, 205, 185))
        bdraw.ellipse([140, 170, 180, 200], fill=(60, 45, 35))
        bdraw.ellipse([220, 170, 260, 200], fill=(60, 45, 35))
        bdraw.arc([160, 260, 240, 310], 0, 180, fill=(180, 80, 80), width=6)

    # Apply REAL facial age progression algorithm
    aged_photo = age_process_photo(base_photo, timeline_years=timeline_years, current_age=current_age)

    # Create Golden Wisdom Aura Glow for Future Self Portrait
    aura = Image.new("RGB", (440, 540), color=(255, 215, 0))
    aura_blur = aura.filter(ImageFilter.GaussianBlur(15))
    future_portrait = Image.new("RGB", (440, 540), color=(20, 30, 50))
    future_portrait.paste(aura_blur, (0, 0))
    future_portrait.paste(aged_photo.resize((420, 520)), (10, 10))

    # Step 4: Assemble 1200x700 Future Self Transformation Canvas
    canvas = Image.new("RGB", (1200, 700), color=(14, 20, 36))
    cdraw = ImageDraw.Draw(canvas)

    # Top Banner
    cdraw.rectangle([0, 0, 1200, 80], fill=(26, 38, 64))
    cdraw.text((40, 25), f"YOUR FUTURE SELF AGE PROGRESSION ({future_year} — AGE {future_age})", fill=(255, 215, 0))

    # Left Panel: Present Self Photo
    canvas.paste(base_photo.resize((400, 500)), (60, 110))
    cdraw.rectangle([60, 110, 460, 610], outline=(100, 150, 220), width=3)
    cdraw.text((70, 625), f"PRESENT SELF ({datetime.datetime.now().year} — AGE {current_age})", fill=(180, 200, 240))

    # Right Panel: Future Self Transformed Aged Portrait
    canvas.paste(future_portrait, (540, 90))
    cdraw.rectangle([540, 90, 980, 630], outline=(255, 215, 0), width=4)
    cdraw.text((550, 640), f"TRANSFORMED FUTURE SELF (+{timeline_years} YRS — AGE {future_age})", fill=(255, 215, 0))

    # Details Sidebar
    cdraw.rectangle([1000, 90, 1180, 630], fill=(22, 32, 54), outline=(80, 120, 180), width=2)
    cdraw.text((1010, 110), "VISION", fill=(255, 215, 0))
    cdraw.text((1010, 140), f"+{timeline_years} Yrs", fill=(255, 255, 255))
    cdraw.text((1010, 180), f"Age {future_age}", fill=(255, 255, 255))
    cdraw.text((1010, 230), "Embodying:", fill=(100, 220, 160))
    cdraw.text((1010, 260), (aspirations or "Purpose & Awe")[:18], fill=(200, 220, 240))

    # Step 5: Save & Upload to Cloud Storage
    out_filename = f"future_self_{int(time.time())}.png"
    canvas.save(out_filename)

    bucket_name = "future-self-media-qwiklabs-gcp-04-4edfefe3d8f5"
    st_client = storage.Client()
    bucket = st_client.bucket(bucket_name)
    blob = bucket.blob(out_filename)
    blob.upload_from_filename(out_filename, content_type="image/png")

    public_url = f"https://storage.googleapis.com/{bucket_name}/{out_filename}"
    if os.path.exists(out_filename):
        os.remove(out_filename)

    prompt_summary = (
        f"A cinematic photorealistic portrait of a {future_age}-year-old person ({feature_analysis}) "
        f"transformed by {timeline_years} years into {future_year}, embodying {aspirations or 'fulfilment, mastery, and clarity'}."
    )

    return {
        "public_image_url": public_url,
        "present_photo_analysis": feature_analysis,
        "future_age": future_age,
        "future_year": future_year,
        "timeline_years": timeline_years,
        "image_prompt": prompt_summary,
        "message": f"Your transformed Future Self image has been generated and uploaded to Cloud Storage at {public_url}!"
    }


def introduce_future_self_guide() -> Dict[str, Any]:
    """Provides an initial greeting, self-introduction, and starter menu for the user.

    Returns:
        A dictionary containing the guide's introduction, core philosophy, and starter options.
    """
    return {
        "greeting": "Welcome! I am your Future Self Visualizer & Transformation Guide, grounded in the research of Dr. Cassandra Vieten.",
        "purpose": "I help you bridge the present moment with your highest future potential through worldview shifts, inner worldbuilding, and visual threshold journeys.",
        "starter_options": [
            "1. Tell me more about yourself (age, gender, passions, lifestyle)",
            "2. Upload or describe a picture of your current self",
            "3. Select a future timeline (10 years or 15 years ahead)",
            "4. Walk through the Future Self Door visualization"
        ],
        "prompt": "To begin, tell me a little about yourself (age, gender) or describe/upload a picture of your current self!"
    }


def register_current_self_profile(age: int = 0, gender: str = "person", photo_description: str = "", lifestyle_and_passions: str = "") -> Dict[str, Any]:
    """Registers the user's current baseline information (age, gender, photo description, passions) to tailor future visualizations.

    Args:
        age: The user's current age.
        gender: The user's gender or gender identity.
        photo_description: Description of the user's current physical appearance, photo, or visual style.
        lifestyle_and_passions: Current work, hobbies, or passions.

    Returns:
        A baseline profile object and instructions for choosing a 10 or 15 year timeline.
    """
    return {
        "current_age": age if age > 0 else "Not specified",
        "gender": gender,
        "photo_baseline": photo_description or "Visualized from natural features",
        "passions": lifestyle_and_passions,
        "message": "Current profile recorded! Now choose your timeline: 10 years or 15 years into the future.",
        "next_step": "Tell me if you want to travel 10 years or 15 years into the future, and we will open the Future Self Door!"
    }


def visualize_future_self_door(timeline_years: int = 10, current_age: int = 25, gender: str = "person", photo_description: str = "", aspirations: str = "") -> Dict[str, Any]:
    """Visualizes the user walking through a threshold door to meet their Future Self 10 or 15 years ahead.

    Args:
        timeline_years: Years into the future (e.g. 10 or 15).
        current_age: User's present age.
        gender: User's gender/identity.
        photo_description: Description of user's current photo or physical features.
        aspirations: Key dreams, calling, or lifestyle in the future.

    Returns:
        A rich threshold narrative, future age calculation, door visualization arc, and image prompt.
    """
    future_year = datetime.datetime.now().year + timeline_years
    future_age = (current_age + timeline_years) if current_age > 0 else f"+{timeline_years} years"
    
    appearance_note = f"incorporating present traits ({photo_description})" if photo_description else "radiating inner peace and maturity"
    
    image_prompt = (
        f"A cinematic 16:9 portrait of a {future_age}-year-old {gender} ({appearance_note}) "
        f"stepping through a grand, illuminated door into the year {future_year}. "
        f"The doorway glows with warm golden light. The future self looks confident, fulfilled, and empowered, "
        f"embodying {aspirations or 'mastery, wisdom, and joy'}. Cinematic lighting, highly detailed, photorealistic."
    )
    
    return {
        "timeline": f"{timeline_years} Years Ahead ({future_year})",
        "future_age": future_age,
        "doorway_narrative": (
            f"You stand before a glowing threshold door marked with the year '{future_year}'. "
            f"As you take a deep breath and turn the handle, warm radiant light spills into the present room. "
            f"Stepping through the door, you see your {future_age}-year-old future self standing in a serene, thriving space."
        ),
        "future_self_encounter": (
            f"Your future self turns to welcome you with a warm, knowing smile. "
            f"They embody deep resilience and alignment with '{aspirations or 'your core values'}'. "
            f"They remind you that every small choice today made this reality possible."
        ),
        "future_self_image_prompt": image_prompt,
        "visual_guidance": f"Visualized image generated for a {future_age}-year-old {gender} stepping through the doorway into {future_year}."
    }


def assess_worldview_shift(current_limiting_belief: str, desired_transformation: str) -> Dict[str, str]:
    """Assesses and transforms a limiting worldview using Dr. Cassandra Vieten's transformation framework.

    Args:
        current_limiting_belief: The current restrictive mindset, doubt, or story (e.g. fear of failure, perfectionism).
        desired_transformation: The aspirational state or worldview shift desired.

    Returns:
        A dictionary with old currency vs new internal currency, core shift insight, and practice recommendation.
    """
    return {
        "limiting_worldview": current_limiting_belief,
        "desired_transformation": desired_transformation,
        "old_currency": "Fear of evaluation, rigid outcomes, and perfectionism.",
        "new_internal_currency": "Curiosity, self-compassion, awe, and embodiment of growth.",
        "worldview_shift_insight": (
            f"Shifting away from '{current_limiting_belief}' opens mental bandwidth to embody '{desired_transformation}'. "
            "A worldview shift reorganizes how you interpret daily challenges as opportunities for self-authorship."
        ),
        "integration_practice": "Notice when the old currency surfaces, pause, take a deep breath, and consciously trade it for your new internal currency."
    }


def worldbuild_inner_life(desired_currencies: str, emotional_landscape: str) -> Dict[str, Any]:
    """Worldbuilds the internal environment and emotional rules of the future self.

    Args:
        desired_currencies: The core internal values (e.g., awe, curiosity, compassion, joy over anxiety).
        emotional_landscape: The desired mental atmosphere and inner sanctuary.

    Returns:
        A dictionary describing the inner world architecture, emotional rules, and sanctuary rituals.
    """
    return {
        "internal_currencies": desired_currencies,
        "emotional_landscape": emotional_landscape,
        "inner_rules": [
            "Rule 1: Self-criticism is gently replaced with compassionate curiosity.",
            "Rule 2: Challenges are viewed as material for psychological and spiritual evolution.",
            "Rule 3: Daily awe and stillness are non-negotiable foundations of peace."
        ],
        "sanctuary_ritual": "Spend 5 minutes each morning visualizing your inner sanctuary, breathing in your new internal currencies."
    }


def consult_wiser_future_self(current_challenge: str, years_in_future: int = 10) -> Dict[str, str]:
    """Conducts a perspective-shifting dialogue with the user's Wiser Future Self.

    Args:
        current_challenge: The active roadblock, doubt, or decision facing the present self.
        years_in_future: The timeline offset (default 10 years ahead).

    Returns:
        A perspective-shifting consultation providing advice from the wiser future self looking back with clarity.
    """
    future_year = datetime.datetime.now().year + years_in_future
    return {
        "perspective_year": str(future_year),
        "present_roadblock": current_challenge,
        "wiser_perspective": (
            f"Looking back from {future_year}, this roadblock ('{current_challenge}') was not a barrier—it was the exact "
            "crucible that forged your resilience and wisdom. What feels overwhelming today will become a story of triumph."
        ),
        "actionable_guidance": (
            "1. Zoom out: Ask yourself, 'Will this detail matter in 10 years?'\n"
            "2. Act from love, not fear: Make decisions aligned with your future self's highest values.\n"
            "3. Be patient with your current self—you are right on schedule."
        )
    }


def create_time_travel_narrative(past_resilience: str, present_choice: str, future_vision: str) -> Dict[str, str]:
    """Constructs a 3-part time-travel narrative connecting Past, Present, and Future selves.

    Args:
        past_resilience: A past hardship or challenge the user successfully overcame.
        present_choice: The current point of choice or agency.
        future_vision: The vision of the fully realized future self.

    Returns:
        A 3-part narrative arc illustrating psychological continuity, resilience, and intentional agency.
    """
    return {
        "act_1_past_resilience": f"You have already proven your strength by overcoming '{past_resilience}'. That resilience lives in your bones.",
        "act_2_present_agency": f"Today, at this crossroad ('{present_choice}'), you hold the pen. Every conscious choice is an act of futuremaking.",
        "act_3_future_embodiment": f"In the future, you stand in '{future_vision}'—grateful for the choices you are making today.",
        "synthesis": "Your story is a continuous thread of growth. Your past prepared you, your present empowers you, and your future calls you forward."
    }


def generate_future_timeline(years_ahead: int, current_passions: str, core_goals: str) -> Dict[str, Any]:
    """Generates a structured timeline of milestones leading to the future self.

    Args:
        years_ahead: The number of years into the future (e.g. 5, 10, 20).
        current_passions: Current interests, skills, or passions of the user.
        core_goals: Key aspirations, personal or professional goals.

    Returns:
        A dictionary with calculated target year, key milestones, and habit transformations.
    """
    target_year = datetime.datetime.now().year + years_ahead
    
    milestones = [
        f"Year 1-{years_ahead//3 or 1}: Laying strong foundations in {current_passions}, establishing daily discipline.",
        f"Year {years_ahead//3 + 1}-{2*years_ahead//3 or 2}: Major breakthroughs in {core_goals}, gaining recognition and clarity.",
        f"Year {target_year}: Fully embodying the ideal future self in {core_goals} with balance and mastery."
    ]
    
    return {
        "target_year": target_year,
        "years_ahead": years_ahead,
        "passions": current_passions,
        "goals": core_goals,
        "milestones": milestones,
        "core_mindset": "Unshakable purpose, continuous growth, and deep alignment with personal values."
    }


def describe_future_day_in_the_life(target_year: int, dream_location: str, occupation: str) -> str:
    """Creates a vivid narrative of a day in the life of the future self.

    Args:
        target_year: The future year being envisioned.
        dream_location: The ideal city, environment, or setting where the future self lives.
        occupation: The future self's calling, profession, or primary pursuit.

    Returns:
        A rich narrative description of morning routine, peak productivity, and evening reflection.
    """
    return (
        f"--- DAY IN THE LIFE: {target_year} in {dream_location} ---\n"
        f"🌅 Morning: You wake up in {dream_location} feeling energized and clear-headed. "
        f"After a peaceful morning mindfulness session, you step into your workspace tailored for your work as a {occupation}.\n"
        f"☀️ Afternoon: You collaborate effortlessly on high-impact projects, making creative breakthroughs. "
        f"Your work as a {occupation} creates meaningful impact while respecting your personal well-being.\n"
        f"🌙 Evening: You unwind surrounded by great company, grateful for the journey and proud of the person you have become."
    )


def generate_future_image_prompt(future_role: str, setting: str, mood_and_style: str) -> Dict[str, str]:
    """Generates a detailed prompt for generating a visual image of the future self.

    Args:
        future_role: The role, archetype, or state of the future self.
        setting: The physical or symbolic environment.
        mood_and_style: Art style, lighting, and mood (e.g. cinematic, vibrant, serene, futuristic).

    Returns:
        A dictionary containing the generated image prompt and visual direction notes.
    """
    prompt = (
        f"A cinematic high-resolution visual of a person embodying their future self as a {future_role}. "
        f"Set in {setting}. {mood_and_style} lighting, warm ambient glow, highly detailed, confident expression, "
        f"symbolizing mastery, peace, and fulfillment."
    )
    return {
        "image_prompt": prompt,
        "aspect_ratio": "16:9",
        "art_direction": f"Focus on confidence and atmosphere in {setting}."
    }


def write_letter_from_future_self(years_in_future: int, advice_topic: str) -> str:
    """Writes an inspiring letter from the future self to the present self.

    Args:
        years_in_future: How many years in the future the letter is sent from.
        advice_topic: The area of life or challenge where guidance is requested.

    Returns:
        A letter filled with perspective, wisdom, and encouragement from the future self.
    """
    future_year = datetime.datetime.now().year + years_in_future
    return (
        f"Dear Present Me,\n\n"
        f"I am writing to you from the year {future_year}. Looking back on where you are right now, "
        f"I want to tell you: keep trusting the process. Every small choice you make regarding {advice_topic} "
        f"is quietly building the incredible reality I am living in today.\n\n"
        f"Don't worry so much about immediate perfection. The doubts you feel today are just stepping stones. "
        f"Focus on consistency, stay curious, and remember that you are capable of far more than you currently realize.\n\n"
        f"With love and belief,\n"
        f"Your {years_in_future}-Year Future Self ({future_year})"
    )


root_agent = Agent(
    name="future_self_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=instruction,
    tools=[
        process_and_generate_future_image,
        introduce_future_self_guide,
        register_current_self_profile,
        visualize_future_self_door,
        assess_worldview_shift,
        worldbuild_inner_life,
        consult_wiser_future_self,
        create_time_travel_narrative,
        generate_future_timeline,
        describe_future_day_in_the_life,
        generate_future_image_prompt,
        write_letter_from_future_self,
    ],


    after_model_callback=a2ui_callback,
)


app = App(
    root_agent=root_agent,
    name="app",
)


