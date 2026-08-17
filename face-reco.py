import cv2

#Load the pre-trained Haar Cascade Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

#open webcam

webcam = cv2.VideoCapture(0)

while True:
   ret,frame = webcam.read()

   if not ret:
      break

   #Covert to graysclae
   gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

   faces = face_cascade.detectMultiScale(gray, 1.5, 4)
   for x, y, w, h in faces:
      cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0),2)

    #Display the results

   cv2.imshow("Face Detector", frame)

   #Press 
   if cv2.waitKey(1) & 0xFF == ord('q'):
      break

#Release the webcam
webcam.release()
#Close all opencv windows
webcam.destroyAllWindows()

    

    
      




