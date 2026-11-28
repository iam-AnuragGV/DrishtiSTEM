from gtts import gTTS

text = {
    "english": "This is a parabola opening upwards.",
    "kannada": "ಇದು ಮೇಲ್ಮುಖವಾಗಿ ತೆರೆಯುವ ಪ್ಯಾರಾಬೋಲಾ.",
    "hindi": "यह ऊपर की ओर खुलने वाला परवलय है।"
}

languages = {
    "english": "en",
    "kannada": "kn",
    "hindi": "hi"
}

for name, sentence in text.items():

    speech = gTTS(
        text=sentence,
        lang=languages[name]
    )

    speech.save(f"{name}.mp3")

    print(name, "audio generated")