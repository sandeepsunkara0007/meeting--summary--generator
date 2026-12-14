from meeting_summarizer.core.privacy import mask_pii, mask_transcript


def test_mask_email_phone_and_card():
    text = ("Mail me at alice@example.com, call +1 555 123 4567, "
            "card 4111 1111 1111 1111.")
    masked = mask_pii(text)
    assert "alice@example.com" not in masked and "[EMAIL]" in masked
    assert "+1 555 123 4567" not in masked and "[PHONE]" in masked
    assert "4111 1111 1111 1111" not in masked and "[CARD]" in masked


def test_mask_disabled_returns_unchanged():
    assert mask_transcript("hi alice@x.com", enabled=False) == "hi alice@x.com"


def test_mask_preserves_names():
    text = "Priya: Elena will review the pool settings."
    assert "Elena" in mask_pii(text)
