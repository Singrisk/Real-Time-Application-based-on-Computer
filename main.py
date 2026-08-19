from Image_detection import image_detection
from webcam_detection import webcam_detection


def main():

    while True:

        print("\n===================================")
        print("     FACE & SMILE DETECTION")
        print("===================================")
        print("1. Image Detection")
        print("2. Webcam Detection")
        print("3. Exit")
        print("===================================")

        choice = input("Enter choice: ")

        if choice == "1":
            image_detection()

        elif choice == "2":
            webcam_detection()

        elif choice == "3":
            print("Exiting...")
            break

        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()