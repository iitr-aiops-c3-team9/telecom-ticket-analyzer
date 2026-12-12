from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_env_is_gitignored():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in lines


def test_env_example_has_required_keys_and_no_real_key():
    text = (ROOT / ".env.example").read_text()
    for key in ("OPENAI_API_KEY", "AWS_REGION", "S3_BUCKET"):
        assert f"{key}=" in text
    assert "sk-your-key-here" in text  # placeholder only
