from gtts import gTTS
import os

text = "Welcome to DrishtiSTEM. This is an audio explanation."

speech = gTTS(text=text, lang="en")

speech.save("test_audio.mp3")

print("Audio generated successfully!")

os.startfile("test_audio.mp3")