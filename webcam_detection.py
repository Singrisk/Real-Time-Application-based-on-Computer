import cv2 as cv
import time

def webcam_detection():
    # --------------------------------------------------
    # Load Haar Cascades
    # --------------------------------------------------

    face_cascade = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    smile_cascade = cv.CascadeClassifier(
        cv.data.haarcascades + "haarcascade_smile.xml"
    )


    # --------------------------------------------------
    # Check Cascades
    # --------------------------------------------------

    if face_cascade.empty():
        print("Error: Face cascade could not be loaded.")
        exit()

    if smile_cascade.empty():
        print("Error: Smile cascade could not be loaded.")
        exit()


    # --------------------------------------------------
    # Start Webcam
    # --------------------------------------------------

    video_cap = cv.VideoCapture(0)

    if not video_cap.isOpened():
        print("Error: Could not open webcam.")
        exit()


    # Set resolution
    video_cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    video_cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)


    # --------------------------------------------------
    # FPS Variables
    # --------------------------------------------------

    previous_time = 0


    # --------------------------------------------------
    # Snapshot Counter
    # --------------------------------------------------

    snapshot_count = 0


    # --------------------------------------------------
    # Main Loop
    # --------------------------------------------------

    while True:

        result, frame = video_cap.read()

        if not result:
            print("Error: Could not read frame.")
            break


        # --------------------------------------------------
        # Convert to Grayscale
        # --------------------------------------------------

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


        # --------------------------------------------------
        # Detect Faces
        # --------------------------------------------------

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )


        # --------------------------------------------------
        # Face Counter
        # --------------------------------------------------

        cv.putText(
            frame,
            f"Faces: {len(faces)}",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )


        # --------------------------------------------------
        # Process Faces
        # --------------------------------------------------

        for i, (x, y, w, h) in enumerate(faces):

            # Face rectangle
            cv.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )


            # Face label
            cv.putText(
                frame,
                f"Face {i + 1}",
                (x, y - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )


            # --------------------------------------------------
            # Face ROI
            # --------------------------------------------------

            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]


            # --------------------------------------------------
            # Smile Detection
            # --------------------------------------------------

            smiles = smile_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.7,
                minNeighbors=20,
                minSize=(30, 30)
            )


            if len(smiles) > 0:

                # Smile status
                cv.putText(
                    frame,
                    "SMILING",
                    (x, y + h + 30),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


                # Smile rectangle
                for (sx, sy, sw, sh) in smiles:

                    cv.rectangle(
                        roi_color,
                        (sx, sy),
                        (sx + sw, sy + sh),
                        (0, 255, 0),
                        2
                    )

            else:

                cv.putText(
                    frame,
                    "NOT SMILING",
                    (x, y + h + 30),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )


        # --------------------------------------------------
        # FPS Calculation
        # --------------------------------------------------

        current_time = time.time()

        if previous_time != 0:
            fps = 1 / (current_time - previous_time)
        else:
            fps = 0

        previous_time = current_time


        cv.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        # --------------------------------------------------
        # Instructions
        # --------------------------------------------------

        cv.putText(
            frame,
            "S: Save Snapshot | Q: Quit",
            (20, 120),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # --------------------------------------------------
        # Display
        # --------------------------------------------------

        cv.imshow(
            "Real-Time Face and Smile Detection",
            frame
        )


        # --------------------------------------------------
        # Keyboard
        # --------------------------------------------------

        key = cv.waitKey(1) & 0xFF


        # Save image
        if key == ord("s"):

            filename = f"output/snapshot_{snapshot_count}.jpg"

            cv.imwrite(filename, frame)

            print(f"Snapshot saved: {filename}")

            snapshot_count += 1


        # Quit
        elif key == ord("q"):
            break


    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    video_cap.release()
    cv.destroyAllWindows()
