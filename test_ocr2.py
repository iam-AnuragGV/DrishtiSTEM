import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# 1. Load your image (update the filename here)
image = cv2.imread("image-2-ocr.jpeg")

# 2. Preprocess: Convert to grayscale and apply thresholding for sharper Indian scripts
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

# 3. Extract text using English, Kannada, and Hindi
text = pytesseract.image_to_string(thresh, lang="eng+kan+hin")

# 4. Save the output to a UTF-8 file so characters don't get garbled
with open("output.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Done! Open output.txt in VS Code to view the extracted text.")