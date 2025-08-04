import cv2
import time

har_cascade= 'cars.xml'
car_cascade= cv2.CascadeClassifier(har_cascade)

if car_cascade.empty():
    raise IOError('There is no car cascade file')

car_video= cv2.VideoCapture('car-video.mp4')
if not car_video.isOpened():
    raise IOError('video file cant be opened')

car_detected= False
detection_time= None

while car_video.isOpened():
    ret, frame= car_video.read()
    if not ret:
        print("End of video")
        break

    gray_frame= cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    car= car_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=3)
    if len(car)>0 and car_detected is False:
        car_detected= True
        detection_time= time.time()
        print("Car detected")

    elif len(car)==0 and car_detected is True:
        car_detected= False
        detection_time= time.time()- detection_time
        print("Car left the frame")
    
    for(x,y,w,h) in car:
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,0,255),2)
    cv2.imshow('Car Detection by Gurleen Kaur', frame)

    if cv2.waitKey(33)==27:
        break        

car_video.release()
cv2.destroyAllWindows()