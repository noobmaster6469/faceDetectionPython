import cv2
import mediapipe as mp
import time


class FaceDetector():
    def __init__(self, minDetectionCon = 0.5):

        print("min detection confidence is",minDetectionCon)

        self.minDetectionCon = minDetectionCon

        self.mpFaceDetection = mp.solutions.face_detection
        self.mpDraw = mp.solutions.drawing_utils

        self.faceDetection = self.mpFaceDetection.FaceDetection(min_detection_confidence=minDetectionCon, model_selection=0)

    def FindFaces(self, img, draw = True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.faceDetection.process(imgRGB)

        bboxs = []
        if self.results.detections:
            for id, detection in enumerate(self.results.detections):
                # mpDraw.draw_detection(img, detection)
                # print(id, detection)
                # print(id, detection.score)
                # print(id, detection.locati    on_data.relative_bounding_box)
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, ic = img.shape

                bbox = int(bboxC.xmin * iw), int(bboxC.ymin * ih),  \
                        int(bboxC.width * iw), int(bboxC.height * ih)

                bboxs.append([id, bbox,detection.score])


                if draw:
                    img = self.FancyDraw(img, bbox)
                    cv2.putText(img, f"{int(detection.score[0] * 100)}%", (bbox[0],bbox[1] - 20), cv2.FONT_HERSHEY_DUPLEX, 3, (255,0,255), 4)

        return img, bboxs


    def FancyDraw(self, img, bbox, l = 50, t = 15, rt=4):
        x,y,w,h = bbox
        x1,y1 = x + w, y + h

        cv2.rectangle(img, bbox, (255, 0, 255), rt)

        # top left x,y
        cv2.line(img, (x,y), (x+l, y), (255,0,255), t)
        cv2.line(img, (x,y), (x, y+l), (255,0,255), t)


        # top left x1,y
        cv2.line(img, (x1,y), (x1-l, y), (255,0,255), t)
        cv2.line(img, (x1,y), (x1, y+l), (255,0,255), t)

        # top left x1,y
        cv2.line(img, (x1,y1), (x1-l, y1), (255,0,255), t)
        cv2.line(img, (x1,y1), (x1, y1-l), (255,0,255), t)

        # top left x1,y
        cv2.line(img, (x,y1), (x+l, y1), (255,0,255), t)
        cv2.line(img, (x,y1), (x, y1-l), (255,0,255), t)

        return img
def main():
    cap = cv2.VideoCapture("Videos/4.mp4")
    # cap = cv2.VideoCapture(0)
    cv2.namedWindow("Image", cv2.WINDOW_NORMAL)

    # Set fixed size (e.g., 640x480)
    cv2.resizeWindow("Image", 800, 520)

    detector = FaceDetector()
    pTime = 0

    while True:
        success, img = cap.read()
        img, bboxs = detector.FindFaces(img)

        print(bboxs)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime



        cv2.putText(img, f"FPS {int(fps)}", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 3, (255, 80, 20), 4)
        cv2.imshow("Image", img)
        cv2.waitKey(1)




if __name__ == "__main__":
    main()