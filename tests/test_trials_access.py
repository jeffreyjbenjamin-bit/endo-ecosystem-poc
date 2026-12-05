"""Clinical Trials: only Admins get the Newsletter checkboxes."""

from streamlit.testing.v1 import AppTest


def _app(can_pick):
    def script(can_pick):
        import src.ui.clinical_trials_tab as ct

        trial = {
            "id": "NCT00000001",
            "url": "https://clinicaltrials.gov/study/NCT00000001",
            "title": "A trial",
            "lead_sponsor": "Acme",
            "sponsor_type": "Industry",
            "study_phase": "Phase 2",
            "status": "Recruiting",
            "primary_completion": "2027-01",
            "primary_completion_type": "Estimated",
            "enrollment": 100,
            "enrollment_type": "Estimated",
            "countries": ["United States"],
            "us_sites": 3,
            "in_newsletter": True,
        }
        ct.load_trials = lambda: {"trials": [trial], "refreshed_at": None}
        ct.render_tab(can_pick_for_newsletter=can_pick)

    at = AppTest.from_function(script, args=(can_pick,))
    return at.run()


def test_admin_sees_newsletter_checkbox():
    at = _app(True)
    assert not at.exception
    assert len(at.checkbox) == 1
    assert any("Newsletter" in m.value for m in at.markdown)
    assert any("marked for the newsletter" in c.value for c in at.caption)


def test_other_users_get_no_newsletter_checkbox():
    at = _app(False)
    assert not at.exception
    assert len(at.checkbox) == 0
    assert not any(m.value == "Newsletter" for m in at.markdown)
    assert not any("marked for the newsletter" in c.value for c in at.caption)
    assert any("A trial" in m.value for m in at.markdown)
