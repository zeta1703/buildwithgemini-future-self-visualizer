from app.agent import (
    assess_worldview_shift,
    worldbuild_inner_life,
    consult_wiser_future_self,
    create_time_travel_narrative,
    introduce_future_self_guide,
    register_current_self_profile,
    visualize_future_self_door,
    process_and_generate_future_image,
)


def test_process_and_generate_future_image():
    res = process_and_generate_future_image(
        image_input="non_existent_test.jpg",
        timeline_years=15,
        current_age=25,
        aspirations="AI researcher"
    )
    assert "public_image_url" in res
    assert "https://storage.googleapis.com/" in res["public_image_url"]
    assert res["timeline_years"] == 15
    assert res["future_age"] == 40


def test_introduce_future_self_guide():
    res = introduce_future_self_guide()
    assert "greeting" in res
    assert len(res["starter_options"]) == 4


def test_register_current_self_profile():
    res = register_current_self_profile(age=28, gender="female", photo_description="dark hair, smile", lifestyle_and_passions="AI & design")
    assert res["current_age"] == 28
    assert res["gender"] == "female"
    assert "dark hair, smile" in res["photo_baseline"]


def test_visualize_future_self_door():
    res = visualize_future_self_door(timeline_years=10, current_age=30, gender="female", photo_description="dark hair, glasses", aspirations="creative director")
    assert "10 Years Ahead" in res["timeline"]
    assert res["future_age"] == 40
    assert "glowing threshold door" in res["doorway_narrative"]
    assert "future_self_image_prompt" in res


def test_assess_worldview_shift():
    res = assess_worldview_shift("fear of failure", "embodied confidence")
    assert res["limiting_worldview"] == "fear of failure"
    assert res["desired_transformation"] == "embodied confidence"
    assert "old_currency" in res
    assert "new_internal_currency" in res


def test_worldbuild_inner_life():
    res = worldbuild_inner_life("awe and curiosity", "peaceful sanctuary")
    assert res["internal_currencies"] == "awe and curiosity"
    assert res["emotional_landscape"] == "peaceful sanctuary"
    assert len(res["inner_rules"]) == 3


def test_consult_wiser_future_self():
    res = consult_wiser_future_self("career uncertainty", years_in_future=10)
    assert res["present_roadblock"] == "career uncertainty"
    assert "wiser_perspective" in res
    assert "actionable_guidance" in res


def test_create_time_travel_narrative():
    res = create_time_travel_narrative("past burnout", "choosing boundaries", "thriving creator")
    assert "past burnout" in res["act_1_past_resilience"]
    assert "choosing boundaries" in res["act_2_present_agency"]
    assert "thriving creator" in res["act_3_future_embodiment"]


