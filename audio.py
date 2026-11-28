from gtts import gTTS
from io import BytesIO

def generate_audio(text, language):

    language_codes = {
        "English": "en",
        "Kannada": "kn",
        "Hindi": "hi"
    }

    lang_code = language_codes[language]

    audio_buffer = BytesIO()

    speech = gTTS(
        text=text,
        lang=lang_code,
        slow=False
    )

    speech.write_to_fp(audio_buffer)

    audio_buffer.seek(0)

    return audio_buffer