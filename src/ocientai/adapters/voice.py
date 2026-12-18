"""Layer 12: voice hooks — STT/TTS adapter interfaces, config-gated.

Providers: mock (default, offline, deterministic) | whisper / piper
(optional extras, lazy-imported). Voice feeds the same chat pipeline:
audio -> transcribe -> ask -> synthesise(answer).
"""


class MockStt:
    def transcribe(self, audio: bytes, language: str = "en") -> str:
        return audio.decode("utf-8", "ignore").strip()


class MockTts:
    def synthesise(self, text: str, language: str = "en") -> bytes:
        return f"[tts:{language}] {text}".encode()


class WhisperStt:
    def __init__(self, model: str = "tiny"):
        try:
            import whisper  # optional extra: openai-whisper
        except ImportError as exc:
            raise RuntimeError("stt_provider=whisper needs pip install openai-whisper") from exc
        self.model = whisper.load_model(model)

    def transcribe(self, audio: bytes, language: str = "en") -> str:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            f.write(audio)
            f.flush()
            return self.model.transcribe(f.name, language=language)["text"].strip()


def make_voice(config):
    """Return (stt, tts) or (None, None) when voice is disabled in config."""
    if not config.ai_flag("voice_enabled", False):
        return None, None
    stt = WhisperStt() if config.ai_flag("stt_provider", "mock") == "whisper" else MockStt()
    # piper TTS is a binary pipeline; mock keeps the interface until configured
    tts = MockTts()
    return stt, tts
