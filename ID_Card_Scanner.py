import numpy as np
import cv2
import docx
import os

if os.path.exists("AttendeeIDs.docx"): 
    os.remove("AttendeeIDs.docx") 
doc = docx.Document()
doc.add_heading('Attendee IDs', 0)
doc.save('AttendeeIDs.docx')

cv2.namedWindow("test")
cam = cv2.VideoCapture(0)
img_counter = 0

while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("test", frame)
    k = cv2.waitKey(1)

    if k % 256 == 27:  # ESC key
        print("Escape hit, closing...")
        break

    elif k % 256 == 32:  # SPACE key
        img_name = f"{img_counter}.png"
        cv2.imwrite(img_name, frame)
        print(f"{img_name} written!")
        img_counter += 1

        Img = cv2.imread(img_name)
        gray = cv2.cvtColor(Img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edged = cv2.Canny(blur, 30, 120)

        # Step 1: Detect ID card
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        card_contour = None
        max_area = 0

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            aspect_ratio = float(w) / h
            if 1.0 < aspect_ratio < 2.5 and area > max_area and area > 15000:
                max_area = area
                card_contour = (x, y, w, h)

        if card_contour is None:
            print("No ID card detected.")
            continue

        # Step 2: Preprocess card region for OCR
        x, y, w, h = card_contour
        card = Img[y:y+h, x:x+w]#range of boundary pixels

        gray_card = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY) #easier to manipulate & takes less memory

        # Apply CLAHE to enhance contrast- contrast imited adaptive histogram equalization, divides image into tiles, avoids too much noise
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_card)

        # Gentle sharpening
        sharpening_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharp = cv2.filter2D(enhanced, -1, sharpening_kernel)

        # Upscale for better OCR
        resized = cv2.resize(sharp, (0, 0), fx=2.5, fy=2.5)
        img_name2=resized.copy()
        cv2.imwrite('processed.png', img_name2)
        doc.add_picture('processed.png')
        doc.save('AttendeeIDs.docx')

cam.release()
cv2.destroyAllWindows()